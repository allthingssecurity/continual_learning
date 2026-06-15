"""
Capacity test: is a sparse 'sketch' key better than the dense key for the fast-weight matrix?

We cram N facts into a fixed associative matrix W (one delta write per fact, superposed),
then measure:
  - RECALL    : avg bits/char on the N stored facts   (lower = remembered)
  - SHAKES    : bits/char on Shakespeare               (lower = base not disturbed)
as N grows. Interference shows up as recall + Shakespeare both rising with N.

Two key encodings (same write rule, same gating-free readout):
  DENSE   : key = normalize(h)            (dim 128, correlated -> more cross-talk)
  FLYHASH : key = top-k of (R @ h)         (dim m, sparse & near-orthogonal -> less cross-talk)
            R = sparse random projection (the fly-olfaction LSH sketch)
"""
import os, sys, math, random, pickle
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from hfcl_gpt import get_device, train_cortex, forward_hidden, DATA
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "nanoGPT"))
from model import GPT, GPTConfig

ROLES = ["king", "queen", "lord", "guard", "keeper", "healer", "scribe", "captain",
         "cook", "smith", "ranger", "pilot", "mayor", "priest", "warden", "miller"]


def rand_name(rng):
    syl = lambda: rng.choice("bcdfgklmnprstv") + rng.choice("aeiou")
    s = (syl() + syl()).capitalize()
    return s + (syl() if rng.random() < 0.5 else "")


def make_facts(n, rng):
    facts = []
    for _ in range(n):
        facts.append(f"The {rng.choice(ROLES)} of {rand_name(rng)} is {rand_name(rng)}.\n")
    return facts


class Matrix:
    def __init__(self, model, device, mode="dense", m=2048, k=32, seed=0):
        self.m_model, self.dev, self.mode, self.k = model, device, mode, k
        V, C = model.lm_head.out_features, model.lm_head.in_features
        self.kdim = C if mode == "dense" else m
        self.W = torch.zeros(V, self.kdim, device=device)
        if mode in ("flyhash", "proj"):
            g = torch.Generator().manual_seed(seed)
            # sparse random projection: each of m rows has ~10% random +-1 entries
            R = (torch.rand(m, C, generator=g) < 0.1).float() * \
                (2 * (torch.rand(m, C, generator=g) < 0.5).float() - 1)
            self.R = R.to(device)

    def key(self, h):
        k = F.normalize(h, dim=-1)
        if self.mode == "dense":
            return k
        z = k @ self.R.t()                                   # (T, m) projection to m dims
        if self.mode == "proj":                              # control: dense, NO sparsify
            return F.normalize(z, dim=-1)
        idx = z.topk(self.k, dim=-1).indices                 # flyhash: winner-take-all
        code = torch.zeros_like(z).scatter_(1, idx, 1.0)     # binary sparse code
        return F.normalize(code, dim=-1)

    @torch.no_grad()
    def write(self, ids, eta=1.0, passes=3):
        x = torch.tensor(ids, device=self.dev)[None]
        for _ in range(passes):
            h, base = forward_hidden(self.m_model, x)
            h, base = h[0], base[0]
            y = torch.tensor(ids[1:] + ids[-1:], device=self.dev)
            key = self.key(h)
            p = F.softmax(base + key @ self.W.t(), dim=-1)
            self.W += eta * (F.one_hot(y, p.size(1)).float() - p).t() @ key

    @torch.no_grad()
    def bpc(self, ids):
        nll, n = 0.0, 0
        block = 64
        for i in range(0, max(1, len(ids) - block), block):
            x = torch.tensor(ids[i:i + block], device=self.dev)[None]
            y = torch.tensor(ids[i + 1:i + 1 + block], device=self.dev)
            h, base = forward_hidden(self.m_model, x); h, base = h[0][:y.numel()], base[0][:y.numel()]
            p = F.softmax(base + self.key(h) @ self.W.t(), dim=-1)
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


def avg_recall(mat, fact_id_list):
    return sum(mat.bpc(ids) for ids in fact_id_list) / len(fact_id_list)


def main():
    device = get_device(); print(f"device = {device}")
    meta = pickle.load(open(os.path.join(DATA, "meta.pkl"), "rb")); stoi = meta["stoi"]
    enc = lambda s: [stoi[c] for c in s]
    torch.manual_seed(1337)
    model = GPT(GPTConfig(block_size=64, vocab_size=65, n_layer=4, n_head=4,
                          n_embd=128, dropout=0.0, bias=False)).to(device)
    train_cortex(model, device, 2500, 64, 32)

    rng = random.Random(0)
    pool = make_facts(200, rng)
    pool_ids = [enc(f) for f in pool]
    shv = list(np.memmap(os.path.join(DATA, "val.bin"), dtype=np.uint16, mode="r")[:8000].astype(np.int64))
    sh0 = base_bpc(model, shv, device)
    rec0 = avg_recall(Matrix(model, device, "dense"), pool_ids[:20])  # base recall (empty W)
    print(f"base: recall {rec0:.3f}  Shakespeare {sh0:.3f}  bits/char")
    print(f"matrix sizes:  dense = 65x128 = {65*128:,}   flyhash = 65x2048 = {65*2048:,} numbers\n")

    Ns = [5, 10, 20, 40, 80, 150]
    rec = {m: [] for m in ["dense", "proj", "fly"]}
    sha = {m: [] for m in ["dense", "proj", "fly"]}
    for N in Ns:
        facts = pool_ids[:N]
        mats = {"dense": Matrix(model, device, "dense"),
                "proj":  Matrix(model, device, "proj", m=2048),
                "fly":   Matrix(model, device, "flyhash", m=2048, k=32)}
        for ids in facts:
            for mt in mats.values():
                mt.write(ids)
        for name, mt in mats.items():
            rec[name].append(avg_recall(mt, facts)); sha[name].append(mt.bpc(shv))

    def show(title, d):
        print(f"\n{title} (lower=better):")
        print(f"{'N facts':>8s}" + "".join(f"{n:>11s}" for n in ["dense-128", "proj-2048", "fly-2048"]))
        for i, N in enumerate(Ns):
            print(f"{N:8d}" + f"{d['dense'][i]:11.3f}{d['proj'][i]:11.3f}{d['fly'][i]:11.3f}")

    show("RECALL on stored facts", rec)
    show("SHAKESPEARE interference", sha)
    print("\n  dense-128 : model's own 128-dim key (correlated)")
    print("  proj-2048 : random projection to 2048 dims, NOT sparsified  (controls for dimension)")
    print("  fly-2048  : projection to 2048 + winner-take-all sparse code (the sketch)")
    print("  -> if fly beats proj, the win is SPARSITY, not just more dimensions.")


if __name__ == "__main__":
    main()
