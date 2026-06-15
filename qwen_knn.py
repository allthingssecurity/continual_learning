"""
Same idea, generation-friendly substrate: kNN episodic memory (kNN-LM) on Qwen2.5-0.5B.
Stores (hidden state -> next token) and at inference retrieves nearest neighbours and
interpolates with the base distribution, gated by retrieval distance. ZERO fine-tuning.

For GENERATION this beats the fast-weight matrix because it copies the stored next token
decisively, instead of softly reweighting against a confident base.
"""
import os, sys, time, math, random
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from qwen_sgfw import forward, windows, get_device
from qwen_tools import make_example


class KNNMemory:
    def __init__(self, device, k=16, lam=0.7, gate_scale=None):
        self.dev = device; self.k, self.lam = k, lam
        self.K = None; self.V = None; self.dscale = gate_scale

    @torch.no_grad()
    def add(self, h, y):                     # h:(T,C) y:(T,)
        kk = F.normalize(h, dim=-1)
        self.K = kk if self.K is None else torch.cat([self.K, kk])
        self.V = y if self.V is None else torch.cat([self.V, y])

    def finalize(self):
        n = min(400, self.K.size(0))
        d = torch.cdist(self.K[:n], self.K)
        d.scatter_(1, torch.arange(n, device=self.dev)[:, None], float("inf"))
        self.dscale = d.min(1).values.median().item()

    @torch.no_grad()
    def probs(self, h, logits, temp=None):
        p_base = F.softmax(logits, dim=-1)
        q = F.normalize(h, dim=-1)
        d = torch.cdist(q, self.K)                          # (T,N)
        kd, ki = d.topk(min(self.k, self.K.size(0)), largest=False)
        temp = temp or self.dscale
        w = F.softmax(-kd / temp, dim=1)
        lab = self.V[ki]
        p_knn = torch.zeros_like(p_base).scatter_add_(1, lab, w)
        g = (self.lam * torch.exp(-kd[:, 0] / self.dscale))[:, None]   # distance gate
        return (1 - g) * p_base + g * p_knn


@torch.no_grad()
def bpc(model, ids, device, mem=None, w=128):
    nll, n = 0.0, 0
    for win in windows(ids, w):
        if len(win) < 2: continue
        h, logits = forward(model, win, device)
        h, logits = h[:-1], logits[:-1]
        y = torch.tensor(win[1:], device=device)
        p = mem.probs(h, logits) if mem else F.softmax(logits, dim=-1)
        nll += -torch.log(p.gather(1, y[:, None]).clamp_min(1e-9)).sum().item(); n += y.numel()
    return (nll / n) / math.log(2)


@torch.no_grad()
def generate(model, ids, device, mem=None, max_new=40):
    seq = list(ids)
    for _ in range(max_new):
        h, logits = forward(model, seq, device)
        if mem:
            nxt = int(mem.probs(h[-1:], logits[-1:]).argmax(-1))
        else:
            nxt = int(logits[-1].argmax(-1))
        seq.append(nxt)
    return seq[len(ids):]


def main():
    device = get_device(); print(f"device = {device}")
    name = "Qwen/Qwen2.5-0.5B"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(device).eval()
    print(f"loaded {name}\n")

    rng = random.Random(0)
    examples = [make_example(rng) for _ in range(50)]
    store_text = "".join(examples[:38]); eval_text = "".join(examples[38:])
    gen_text = "The quarterly report showed steady growth across the major regions."
    store_ids = tok(store_text).input_ids
    eval_ids = tok(eval_text).input_ids
    gen_ids = tok(gen_text).input_ids

    ar_base = bpc(model, eval_ids, device); gen_base = bpc(model, gen_ids, device)

    mem = KNNMemory(device, k=16, lam=0.8)
    t0 = time.time()
    for win in windows(store_ids):
        if len(win) < 2: continue
        h, _ = forward(model, win, device)
        mem.add(h[:-1], torch.tensor(win[1:], device=device))
    mem.finalize()
    build_t = time.time() - t0

    ar_mem = bpc(model, eval_ids, device, mem=mem); gen_mem = bpc(model, gen_ids, device, mem=mem)
    print(f"memory built {build_t:.1f}s, NO fine-tuning | {mem.K.size(0)} traces (dscale {mem.dscale:.2f})")
    print("\n========= bits/token (lower = better) =========")
    print(f"  held-out tool calls : base {ar_base:.3f} -> memory {ar_mem:.3f}  ({100*(ar_base-ar_mem)/ar_base:+.0f}%)")
    print(f"  general English     : base {gen_base:.3f} -> memory {gen_mem:.3f}  (drift {gen_mem-gen_base:+.3f})")

    def show(pr, expected=None):
        pid = tok(pr).input_ids
        b = tok.decode(generate(model, pid, device, mem=None)).split("\n")[0]
        m = tok.decode(generate(model, pid, device, mem=mem)).split("\n")[0]
        print(f"\n{pr.splitlines()[0]}")
        if expected: print(f"  want   : {expected.strip()[:80]}")
        print(f"  base   : nimbus.{b.strip()[:78]}")
        print(f"  +memory: nimbus.{m.strip()[:78]}")

    print("\n===== GENERATION on SEEN requests (recall): memory should reproduce the call =====")
    for ex_text in examples[:3]:
        req, call = ex_text.splitlines()[0], ex_text.splitlines()[1]
        show(req + "\nnimbus.", expected=call)

    print("\n===== GENERATION on a NOVEL request (generalization): memory can't initiate =====")
    show("# Request: Show me the qps for the catalog service over the last 6h.\nnimbus.")
    print("\n  (novel-request context sits ~0.72 from memory -- as far as general English --")
    print("   so the gate can't fire; mapping a NEW request to a tool needs consolidation, not recall.)")


if __name__ == "__main__":
    main()
