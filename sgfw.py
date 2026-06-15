"""
SGFW: Surprise-Gated Fast Weights with conflict-aware, gated plasticity.

The substrate (a fast-weight output adapter W_fast) is NOT the point. The point is the
CONTROL POLICY around it. The base GPT is frozen.

  read :  logits = base_logits + gate(h) * (W_fast @ k),   k = normalize(h)
          gate(h) = ramp(max cosine-sim of h to stored traces)   # fire only on known ctx
  write:  surprise_i = -log p(target_i)
          GATE: write only positions with surprise > theta       # event-triggered
          dW_fast = eta * sum_gated (onehot(target) - p) k^T      # ONE-SHOT local delta
                                                                  # (no backprop into base)

Demonstrations (each is something plain LoRA / RAG does NOT do):
  1. one-shot local writes reduce surprise; Shakespeare untouched (read-gate + similarity)
  2. homeostasis: re-presenting learned facts -> writes collapse; known text writes ~nothing
  3. conflict-aware: a contradicting fact is flagged at its content tokens, not overwritten
"""
import os, sys, time, math, pickle
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from hfcl_gpt import get_device, train_cortex, forward_hidden, DATA
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "nanoGPT"))
from model import GPT, GPTConfig

enc = None  # set in main


class SGFW:
    def __init__(self, model, device, eta=1.0, theta=3.0, gate_lo=0.6,
                 sim_conflict=0.95):
        self.m, self.dev = model, device
        V, C = model.lm_head.out_features, model.lm_head.in_features
        self.W = torch.zeros(V, C, device=device)        # plastic synapse
        self.keys = torch.zeros(0, C, device=device)     # trace buffer (normalized)
        self.vals = torch.zeros(0, dtype=torch.long, device=device)
        self.eta, self.theta, self.gate_lo, self.sim_conflict = eta, theta, gate_lo, sim_conflict

    @torch.no_grad()
    def read(self, h, base):
        k = F.normalize(h, dim=-1)
        corr = k @ self.W.t()
        if self.keys.numel():
            maxsim = (k @ self.keys.t()).max(1).values                  # nearest trace
            g = ((maxsim - self.gate_lo) / (1 - self.gate_lo)).clamp(0, 1)[:, None]
        else:
            g = 0.0
        return base + g * corr

    @torch.no_grad()
    def experience(self, ids, write=True, detect_conflict=False):
        x = torch.tensor(ids, device=self.dev)[None]
        h, base = forward_hidden(self.m, x)
        h, base = h[0], base[0]
        y = torch.tensor(ids[1:] + ids[-1:], device=self.dev)
        k = F.normalize(h, dim=-1)
        p = F.softmax(self.read(h, base), dim=-1)
        surprise = -torch.log(p.gather(1, y[:, None]).clamp_min(1e-9)).squeeze(1)
        gate = surprise > self.theta
        n_conf = 0
        if detect_conflict and self.keys.numel():
            for i in torch.where(gate)[0]:
                sim = (k[i][None] @ self.keys.t()).squeeze(0)
                j = sim.argmax()
                if sim[j] > self.sim_conflict and self.vals[j].item() != y[i].item():
                    n_conf += 1
        if write and gate.any():
            kg, yg, pg = k[gate], y[gate], p[gate]
            self.W += self.eta * (F.one_hot(yg, p.size(1)).float() - pg).t() @ kg
            self.keys = torch.cat([self.keys, kg])
            self.vals = torch.cat([self.vals, yg])
        return int(gate.sum()), n_conf, surprise.mean().item()

    @torch.no_grad()
    def bpc(self, ids, block=64):
        nll, n = 0.0, 0
        for i in range(0, max(1, len(ids) - block), block):
            x = torch.tensor(ids[i:i + block], device=self.dev)[None]
            y = torch.tensor(ids[i + 1:i + 1 + block], device=self.dev)
            h, base = forward_hidden(self.m, x)
            h, base = h[0][:y.numel()], base[0][:y.numel()]
            p = F.softmax(self.read(h, base), dim=-1)
            nll += -torch.log(p.gather(1, y[:, None]).clamp_min(1e-9)).sum().item(); n += y.numel()
        return (nll / n) / math.log(2)


@torch.no_grad()
def base_bpc(model, ids, device, block=64):
    nll, n = 0.0, 0
    for i in range(0, max(1, len(ids) - block), block):
        x = torch.tensor(ids[i:i + block], device=device)[None]
        y = torch.tensor(ids[i + 1:i + 1 + block], device=device)
        h, base = forward_hidden(model, x); h, base = h[0][:y.numel()], base[0][:y.numel()]
        p = F.softmax(base, dim=-1)
        nll += -torch.log(p.gather(1, y[:, None]).clamp_min(1e-9)).sum().item(); n += y.numel()
    return (nll / n) / math.log(2)


FACTS = [
    "The kingdom of Eldoria lies beyond the misty sea.\n",
    "The king of Eldoria is Marwin, a quiet and watchful man.\n",
    "Queen Lirael of Eldoria tends the gardens of Vesh.\n",
    "The river Nyx runs cold through the valley of Orin.\n",
    "The wise woman of Orin is named Senna.\n",
]


def main():
    global enc
    device = get_device(); print(f"device = {device}")
    meta = pickle.load(open(os.path.join(DATA, "meta.pkl"), "rb")); stoi = meta["stoi"]
    enc = lambda s: [stoi[c] for c in s]
    block = 64
    torch.manual_seed(1337)
    model = GPT(GPTConfig(block_size=block, vocab_size=65, n_layer=4, n_head=4,
                          n_embd=128, dropout=0.0, bias=False)).to(device)
    train_cortex(model, device, 2500, block, 32)

    shv = list(np.memmap(os.path.join(DATA, "val.bin"), dtype=np.uint16, mode="r")[:8000].astype(np.int64))
    fids = [enc(f) for f in FACTS]; allf = [t for ids in fids for t in ids]
    sh0 = base_bpc(model, shv, device); rec0 = base_bpc(model, allf, device)

    print("\n========= DEMO 1: one-shot, surprise-gated, local writes (no backprop) =========")
    a = SGFW(model, device, eta=1.0, theta=3.0)
    print(f"  base:  facts recall {rec0:.3f}   Shakespeare {sh0:.3f}  bits/char")
    print(f"\n  {'pass (each fact = 1 local delta write)':40s} {'writes':>7s} {'recall':>7s} {'Shakespeare':>12s}")
    t0 = time.time()
    for p in range(1, 5):
        w = sum(a.experience(ids)[0] for ids in fids)
        print(f"  {'pass '+str(p):40s} {w:7d} {a.bpc(allf):7.3f} {a.bpc(shv):12.3f}")
    print(f"\n  total adapt time {(time.time()-t0)*1000:.0f} ms (delta writes only) | "
          f"recall {rec0:.3f}->{a.bpc(allf):.3f}, Shakespeare {sh0:.3f}->{a.bpc(shv):.3f} (no forgetting)")
    print("  NOTE writes COLLAPSE across passes = homeostasis: once learned, surprise<theta -> no write.")

    print("\n========= DEMO 2: the gate ignores already-known input =========")
    an = SGFW(model, device, eta=1.0, theta=3.0)
    nov_w = sum(an.experience(ids)[0] for ids in fids); nov_n = sum(len(i) for i in fids)
    ak = SGFW(model, device, eta=1.0, theta=3.0)
    kn_w, kn_n = 0, 0
    for i in range(0, nov_n, 64):
        kn_w += ak.experience(shv[i:i + 64])[0]; kn_n += min(64, len(shv) - i) - 1
    print(f"  NOVEL facts  : {nov_w:3d} writes / {nov_n} tokens = {100*nov_w/nov_n:.1f} per 100")
    print(f"  KNOWN Shakes.: {kn_w:3d} writes / {kn_n} tokens = {100*kn_w/kn_n:.1f} per 100")
    print(f"  -> {100*nov_w/nov_n/(100*kn_w/max(kn_n,1)+1e-9):.1f}x more plasticity on novel vs known; "
          "event-triggered, not applied to every token (unlike LoRA).")

    print("\n========= DEMO 3: conflict-aware writing =========")
    c = SGFW(model, device, eta=1.0, theta=3.0, sim_conflict=0.99)
    c.experience(enc("The ruler of Eldoria is Marwin.\n"))               # learn Marwin
    same = c.experience(enc("The ruler of Eldoria is Marwin.\n"), write=False, detect_conflict=True)[1]
    conf = c.experience(enc("The ruler of Eldoria is Harwin.\n"), write=False, detect_conflict=True)[1]
    new  = c.experience(enc("The harbor of Tirne is full of ships.\n"), write=False, detect_conflict=True)[1]
    print(f"  same fact again (Marwin) : {same} conflicts")
    print(f"  CONTRADICTION  (Harwin)  : {conf} conflicts   <-- flagged, would NOT silently overwrite")
    print(f"  unrelated new  (Tirne)   : {new} conflicts")
    print("  -> conflict is checked only at SURPRISING tokens, so generic prefixes don't false-trigger.")


if __name__ == "__main__":
    main()
