"""
SGFW on a REAL pretrained LLM (Qwen2.5-0.5B), adapting to an SAP-Ariba-style cXML corpus
with NO fine-tuning -- only forward passes + sparse fast-weight memory writes.

  key   = FlyHash sparse code of the LLM's hidden state   (the sketch we validated)
  write = one-shot delta into a fast-weight matrix, RESTRICTED to tokens that appear in
          the corpus (so the matrix is tiny despite the 152k vocab)
  read  = base logits + similarity-gated fast-weight correction
  gate  = surprise-gated writes (event-triggered) + similarity-gated reads (protect base)

Measured: bits/token on HELD-OUT Ariba text (base vs +memory) and on GENERAL English
(control: memory must not hurt it).  No gradients anywhere.

NOTE: real SAP Ariba source is proprietary/unavailable; this uses the PUBLIC cXML
document format (the actual Ariba integration format) as a representative niche corpus.
"""
import os, sys, time, math
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ARIBA = r"""<?xml version="1.0" encoding="UTF-8"?>
<cXML payloadID="978979621537@premier.workchairs.com" timestamp="2024-01-09T08:42:00-08:00">
  <Header>
    <From><Credential domain="DUNS"><Identity>83528721</Identity></Credential></From>
    <To><Credential domain="DUNS"><Identity>65652314</Identity></Credential></To>
    <Sender><Credential domain="NetworkID"><Identity>premier</Identity><SharedSecret>secret</SharedSecret></Credential><UserAgent>Ariba Network V1.0</UserAgent></Sender>
  </Header>
  <Request>
    <PunchOutSetupRequest operation="create">
      <BuyerCookie>34234234ADFSDF234234</BuyerCookie>
      <Extrinsic name="UserEmail">jsmith@buyer.com</Extrinsic>
      <BrowserFormPost><URL>https://buyer.com/cxml/punchout</URL></BrowserFormPost>
      <SupplierSetup><URL>https://supplier.com/cxml/setup</URL></SupplierSetup>
    </PunchOutSetupRequest>
  </Request>
</cXML>
<cXML payloadID="1233444125@workchairs.com" timestamp="2024-01-09T09:10:00-08:00">
  <Header>
    <From><Credential domain="NetworkID"><Identity>workchairs</Identity></Credential></From>
    <To><Credential domain="DUNS"><Identity>65652314</Identity></Credential></To>
    <Sender><Credential domain="NetworkID"><Identity>workchairs</Identity><SharedSecret>secret</SharedSecret></Credential><UserAgent>Workchairs cXML</UserAgent></Sender>
  </Header>
  <Message>
    <PunchOutOrderMessage>
      <BuyerCookie>34234234ADFSDF234234</BuyerCookie>
      <PunchOutOrderMessageHeader operationAllowed="edit">
        <Total><Money currency="USD">763.20</Money></Total>
      </PunchOutOrderMessageHeader>
      <ItemIn quantity="3"><ItemID><SupplierPartID>5555</SupplierPartID></ItemID>
        <ItemDetail><UnitPrice><Money currency="USD">254.40</Money></UnitPrice>
          <Description xml:lang="en">Excelsior Desk Chair</Description>
          <UnitOfMeasure>EA</UnitOfMeasure><Classification domain="UNSPSC">5136030000</Classification></ItemDetail>
      </ItemIn>
    </PunchOutOrderMessage>
  </Message>
</cXML>
<cXML payloadID="32232995@buyer.com" timestamp="2024-01-09T10:05:00-08:00">
  <Header>
    <From><Credential domain="NetworkID"><Identity>buyersystems</Identity></Credential></From>
    <To><Credential domain="DUNS"><Identity>65652314</Identity></Credential></To>
    <Sender><Credential domain="NetworkID"><Identity>buyersystems</Identity><SharedSecret>abracadabra</SharedSecret></Credential><UserAgent>Buyer cXML</UserAgent></Sender>
  </Header>
  <Request deploymentMode="production">
    <OrderRequest>
      <OrderRequestHeader orderID="DO1234" orderDate="2024-01-09T10:05:00-08:00" type="new">
        <Total><Money currency="USD">763.20</Money></Total>
        <ShipTo><Address addressID="1000"><Name xml:lang="en">Buyer Inc</Name>
          <PostalAddress><Street>123 Main Street</Street><City>Sunnyvale</City>
            <State>CA</State><PostalCode>94089</PostalCode><Country isoCountryCode="US">United States</Country></PostalAddress></Address></ShipTo>
        <BillTo><Address addressID="2000"><Name xml:lang="en">Buyer Inc Billing</Name></Address></BillTo>
      </OrderRequestHeader>
      <ItemOut quantity="3" lineNumber="1"><ItemID><SupplierPartID>5555</SupplierPartID></ItemID>
        <ItemDetail><UnitPrice><Money currency="USD">254.40</Money></UnitPrice>
          <Description xml:lang="en">Excelsior Desk Chair</Description>
          <UnitOfMeasure>EA</UnitOfMeasure></ItemDetail></ItemOut>
    </OrderRequest>
  </Request>
</cXML>
<cXML payloadID="55512377@supplier.com" timestamp="2024-01-09T11:30:00-08:00">
  <Header>
    <From><Credential domain="DUNS"><Identity>65652314</Identity></Credential></From>
    <To><Credential domain="NetworkID"><Identity>buyersystems</Identity></Credential></To>
    <Sender><Credential domain="NetworkID"><Identity>supplier</Identity><SharedSecret>secret</SharedSecret></Credential><UserAgent>Supplier cXML</UserAgent></Sender>
  </Header>
  <Request>
    <ConfirmationRequest>
      <ConfirmationHeader type="accept" noticeDate="2024-01-09T11:30:00-08:00">
        <Total><Money currency="USD">763.20</Money></Total></ConfirmationHeader>
      <OrderReference orderID="DO1234"><DocumentReference payloadID="32232995@buyer.com"/></OrderReference>
    </ConfirmationRequest>
  </Request>
</cXML>"""

GENERAL = """The river wound slowly through the green valley, and the travelers paused to rest.
She opened the old book and began to read aloud to the children by the fire.
Economic growth slowed in the third quarter as consumer spending weakened across regions.
He argued that the experiment, while elegant, did not control for several confounding factors."""


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class FlyMemory:
    def __init__(self, model, device, m=2048, k=32, eta=1.0, theta=2.0, gate_lo=0.5, seed=0):
        self.model, self.dev = model, device
        self.m, self.k, self.eta, self.theta, self.gate_lo = m, k, eta, theta, gate_lo
        C = model.config.hidden_size
        g = torch.Generator().manual_seed(seed)
        R = (torch.rand(m, C, generator=g) < 0.1).float() * (2 * (torch.rand(m, C, generator=g) < 0.5).float() - 1)
        self.R = R.to(device)
        self.obs = None; self.id2row = None; self.W = None
        self.Kbuf = torch.zeros(0, m, device=device)

    def key(self, h):
        z = F.normalize(h, dim=-1) @ self.R.t()
        idx = z.topk(self.k, dim=-1).indices
        code = torch.zeros_like(z).scatter_(1, idx, 1.0)
        return F.normalize(code, dim=-1)

    def set_vocab(self, observed_ids):
        self.obs = torch.tensor(sorted(observed_ids), device=self.dev)
        self.id2row = torch.full((self.model.config.vocab_size,), -1, dtype=torch.long, device=self.dev)
        self.id2row[self.obs] = torch.arange(self.obs.numel(), device=self.dev)
        self.W = torch.zeros(self.obs.numel(), self.m, device=self.dev)

    @torch.no_grad()
    def write(self, h, logits, y):
        key = self.key(h)
        corr = key @ self.W.t()                                   # (T, U)
        full = logits.clone(); full[:, self.obs] += corr
        p = F.softmax(full, dim=-1)
        surprise = -torch.log(p.gather(1, y[:, None]).clamp_min(1e-9)).squeeze(1)
        gate = surprise > self.theta
        if gate.any():
            kg, yg = key[gate], y[gate]
            rows = self.id2row[yg]
            onehot = torch.zeros(kg.size(0), self.obs.numel(), device=self.dev)
            onehot[torch.arange(kg.size(0)), rows] = 1.0
            p_obs = p[gate][:, self.obs]
            self.W += self.eta * (onehot - p_obs).t() @ kg
            self.Kbuf = torch.cat([self.Kbuf, kg])
        return int(gate.sum()), int(gate.numel())

    @torch.no_grad()
    def read(self, h, logits):
        if self.Kbuf.numel() == 0:
            return logits
        key = self.key(h)
        maxsim = (key @ self.Kbuf.t()).max(1).values
        g = ((maxsim - self.gate_lo) / (1 - self.gate_lo)).clamp(0, 1)[:, None]
        full = logits.clone(); full[:, self.obs] += g * (key @ self.W.t())
        return full


@torch.no_grad()
def forward(model, ids, device):
    x = torch.tensor(ids, device=device)[None]
    h = model.model(x).last_hidden_state[0]
    return h, model.lm_head(h.unsqueeze(0))[0]


def windows(ids, w=128):
    return [ids[i:i + w] for i in range(0, len(ids), w)]


@torch.no_grad()
def bpc_tokens(model, ids, device, mem=None, w=128):
    nll, n = 0.0, 0
    for win in windows(ids, w):
        if len(win) < 2:
            continue
        h, logits = forward(model, win, device)
        h, logits = h[:-1], logits[:-1]
        y = torch.tensor(win[1:], device=device)
        lg = mem.read(h, logits) if mem else logits
        p = F.softmax(lg, dim=-1)
        nll += -torch.log(p.gather(1, y[:, None]).clamp_min(1e-9)).sum().item(); n += y.numel()
    return (nll / n) / math.log(2)


def main():
    device = get_device(); print(f"device = {device}")
    name = "Qwen/Qwen2.5-0.5B"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(device).eval()
    print(f"loaded {name}: vocab {model.config.vocab_size}, hidden {model.config.hidden_size}\n")

    docs = [d for d in ARIBA.split("</cXML>") if d.strip()]
    docs = [d + "</cXML>" for d in docs]
    store_text = "".join(docs[:3])          # learn from 3 docs
    eval_text = docs[3]                       # held-out 4th doc (same cXML structure)
    store_ids = tok(store_text).input_ids
    eval_ids = tok(eval_text).input_ids
    gen_ids = tok(GENERAL).input_ids
    print(f"store {len(store_ids)} tokens | held-out Ariba {len(eval_ids)} | general {len(gen_ids)}")

    # baselines (no memory)
    ar_base = bpc_tokens(model, eval_ids, device)
    gen_base = bpc_tokens(model, gen_ids, device)

    # build memory: surprise-gated one-shot writes over the store docs (a few passes)
    mem = FlyMemory(model, device, m=2048, k=32, eta=1.0, theta=2.0, gate_lo=0.5)
    observed = set()
    for win in windows(store_ids):
        observed.update(win[1:])
    mem.set_vocab(observed)
    t0 = time.time(); wrote = total = 0
    for _ in range(3):
        for win in windows(store_ids):
            if len(win) < 2: continue
            h, logits = forward(model, win, device)
            w, t = mem.write(h[:-1], logits[:-1], torch.tensor(win[1:], device=device))
            wrote += w; total += t
    build_t = time.time() - t0

    ar_mem = bpc_tokens(model, eval_ids, device, mem=mem)
    gen_mem = bpc_tokens(model, gen_ids, device, mem=mem)

    print(f"\nmemory built in {build_t:.1f}s (NO fine-tuning) | "
          f"matrix {tuple(mem.W.shape)} | traces {mem.Kbuf.shape[0]} | "
          f"writes {wrote}/{total} ({100*wrote/total:.0f}% surprising)")
    print("\n================ bits/token (lower = better) ================")
    print(f"{'corpus':28s} {'base':>8s} {'+memory':>9s} {'change':>8s}")
    print(f"{'HELD-OUT Ariba cXML':28s} {ar_base:8.3f} {ar_mem:9.3f} {ar_mem-ar_base:+8.3f}")
    print(f"{'general English (control)':28s} {gen_base:8.3f} {gen_mem:9.3f} {gen_mem-gen_base:+8.3f}")
    print(f"\n  Ariba improvement: {100*(ar_base-ar_mem)/ar_base:.0f}%   "
          f"general drift: {gen_mem-gen_base:+.3f} (gate should keep ~0)")


if __name__ == "__main__":
    main()
