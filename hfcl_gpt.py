"""
HFCL for a language model (sec 10):  frozen nanoGPT (slow cortex)
                                    + episodic memory over hidden states (hippocampus)
                                    + retrieval-augmented inference (kNN-LM gate lambda).

Experiment: the GPT is trained ONLY on Shakespeare. We then introduce a NEW "world"
(invented facts/names it never saw) and let it learn that world TWO ways:

  A. MEMORY (HFCL fast path): run the new text through the frozen model once, store
     (hidden -> next char) pairs. At inference, interpolate base logits with a kNN
     vote.  No gradient. One pass.
  B. FINE-TUNE (rewrite weights): SGD the whole model on the new text.

We measure bits/char on (new world) and (Shakespeare) for both -> the HFCL claim is:
memory adapts to the new world AND leaves Shakespeare untouched (no forgetting),
while fine-tuning learns the new world but DEGRADES Shakespeare.
"""
import os, sys, time, math, argparse, pickle, copy
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "nanoGPT"))
from model import GPT, GPTConfig

DATA = os.path.join(os.path.dirname(__file__), "nanoGPT/data/shakespeare_char")


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---- the new "world" the cortex never saw (same 65-char vocab) ----
# Recurring entities (Eldoria, Marwin, Vesh, Nyx, Orin, Lirael, Bram, Senna, Karn,
# Doran) so that held-out lines concern entities introduced elsewhere -> the world is
# LEARNABLE: consolidation can generalize, not just memorise.
NEW_WORLD = """The kingdom of Eldoria lies beyond the misty sea.
The king of Eldoria is Marwin, a quiet and watchful man.
Marwin rules the land of Eldoria from the high tower of Vesh.
The tower of Vesh stands above the silver river Nyx.
The river Nyx runs cold through the green valley of Orin.
Queen Lirael of Eldoria tends the gardens of Vesh.
Lirael is the wife of Marwin and the queen of Eldoria.
The guard of the tower of Vesh is a tall soldier named Bram.
Bram carries a lantern of pale blue glass through the night.
The wise woman of Orin is named Senna.
Senna reads the stars above the river Nyx.
Senna once taught the young queen Lirael in the valley of Orin.
The children of Eldoria sing of the misty sea and the river Nyx.
Far to the north of Eldoria stands the frozen city of Karn.
The lord of Karn is the stern captain Doran.
Doran keeps the gate of Karn against the cold winter wind.
The road from Orin to Karn is long and the winter is hard.
Travelers from Orin bring salt and amber to the city of Karn.
Marwin and Doran are old friends from the war of the misty sea.
The amber of Karn is traded for the silver of the river Nyx.
Bram guards Vesh while Senna watches the stars over Orin.
The kingdom of Eldoria and the city of Karn share the long road.
"""


def get_batch(split, block, bs, device):
    d = np.memmap(os.path.join(DATA, f"{split}.bin"), dtype=np.uint16, mode="r")
    ix = torch.randint(len(d) - block, (bs,))
    x = torch.stack([torch.from_numpy(d[i:i + block].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(d[i + 1:i + 1 + block].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


def train_cortex(model, device, iters, block, bs, lr=1e-3):
    print(f"=== slow cortex: training GPT on Shakespeare ({iters} iters) ===")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99))
    model.train()
    t0 = time.time()
    for it in range(1, iters + 1):
        x, y = get_batch("train", block, bs, device)
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if it % (iters // 4) == 0:
            print(f"  iter {it}/{iters}  train CE {loss.item():.3f}  {time.time()-t0:.0f}s")
    model.eval()


# ---- hidden states (key) + base logits, teacher-forced ---- #
def forward_hidden(model, idx):
    b, t = idx.size()
    pos = torch.arange(0, t, dtype=torch.long, device=idx.device)
    x = model.transformer.drop(model.transformer.wte(idx) + model.transformer.wpe(pos))
    for blk in model.transformer.h:
        x = blk(x)
    x = model.transformer.ln_f(x)            # hidden (b, t, C)  -- the memory KEY
    logits = model.lm_head(x)
    return x, logits


def windows(ids, block, stride=None):
    stride = stride or block
    out = []
    for i in range(0, max(1, len(ids) - block), stride):
        out.append((ids[i:i + block], ids[i + 1:i + 1 + block]))
    if not out:  # short text
        out.append((ids[:-1], ids[1:]))
    return out


@torch.no_grad()
def build_memory(model, ids, block, device, stride=8):
    """Hippocampal write: forward passes over the new text -> (keys, next-char values).
       Overlapping windows (stride<block) densify memory -> richer context matches."""
    keys, vals = [], []
    for x, y in windows(ids, min(block, len(ids) - 1), stride):
        x = torch.tensor(x, device=device)[None]
        h, _ = forward_hidden(model, x)
        keys.append(h[0]); vals.append(torch.tensor(y, device=device))
    return torch.cat(keys), torch.cat(vals)   # (N,C), (N,)


def train_consolidate(model, nw_ids, block, bs, device, steps, lr, replay_ratio):
    """CONSOLIDATION (sec 7): replay the new world INTERLEAVED with rehearsed Shakespeare.
       Interleaving is what lets the slow weights absorb the new world WITHOUT forgetting."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99))
    model.train()
    xb = torch.tensor(nw_ids, device=device)
    n_sh = int(round(bs * replay_ratio))           # rehearsal rows from old corpus
    n_new = bs - n_sh
    t0 = time.time()
    for _ in range(steps):
        # new-world rows
        i = torch.randint(0, max(1, len(nw_ids) - block - 1), (max(1, n_new),))
        xn = torch.stack([xb[j:j + block] for j in i])
        yn = torch.stack([xb[j + 1:j + 1 + block] for j in i])
        if n_sh > 0:                          # rehearsed Shakespeare (replay)
            xs, ys = get_batch("train", block, n_sh, device)
            x = torch.cat([xn, xs]); y = torch.cat([yn, ys])
        else:
            x, y = xn, yn
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    model.eval()
    return time.time() - t0


@torch.no_grad()
def mem_dscale(mem, k=16):
    """typical in-domain retrieval distance: median nearest-neighbour dist within memory."""
    K = mem[0]
    n = min(512, K.size(0))
    d = torch.cdist(K[:n], K)
    d.scatter_(1, torch.arange(n, device=K.device)[:, None], float("inf"))  # exclude self
    return d.min(1).values.median().item()


@torch.no_grad()
def eval_bpc(model, ids, block, device, mem=None, lam=0.0, k=16, temp=10.0, dscale=None):
    """bits/char. With a confidence GATE (sec 4): per-position lambda decays with the
       distance to the nearest stored memory, so memory turns OFF for out-of-domain text."""
    V = model.lm_head.out_features
    tot_nll, tot_n = 0.0, 0
    K = (mem[0] if mem else None)
    Vk = (mem[1] if mem else None)
    for x, y in windows(ids, min(block, len(ids) - 1)):
        xi = torch.tensor(x, device=device)[None]
        yi = torch.tensor(y, device=device)
        h, logits = forward_hidden(model, xi)
        h, logits = h[0], logits[0]                     # (T,C),(T,V)
        p_base = F.softmax(logits, dim=-1)
        if mem and lam > 0:
            d = torch.cdist(h, K)                       # (T,N)
            kd, ki = d.topk(min(k, K.size(0)), largest=False)
            w = F.softmax(-kd / temp, dim=1)            # (T,k)
            lab = Vk[ki]                                # (T,k)
            p_knn = torch.zeros(h.size(0), V, device=device).scatter_add_(1, lab, w)
            # confidence gate: g = lam * exp(-d_nearest / dscale)
            g = lam * torch.exp(-kd[:, 0] / dscale) if dscale else lam
            g = g[:, None]
            p = (1 - g) * p_base + g * p_knn
        else:
            p = p_base
        nll = -torch.log(p.gather(1, yi[:, None]).clamp_min(1e-9)).sum().item()
        tot_nll += nll; tot_n += yi.numel()
    return (tot_nll / tot_n) / math.log(2)              # bits/char


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=2500)
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lam", type=float, default=0.95)       # max gate strength
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temp_frac", type=float, default=0.25) # temp = temp_frac * dscale
    ap.add_argument("--stride", type=int, default=4)         # memory density
    ap.add_argument("--cons_steps", type=int, default=300)
    ap.add_argument("--cons_lr", type=float, default=3e-4)
    ap.add_argument("--replay_ratio", type=float, default=0.5)
    ap.add_argument("--ft_steps", type=int, default=300)
    args = ap.parse_args()

    device = get_device()
    print(f"device = {device}")
    meta = pickle.load(open(os.path.join(DATA, "meta.pkl"), "rb"))
    stoi, itos = meta["stoi"], meta["itos"]

    bad = set(ch for ch in NEW_WORLD if ch not in stoi)
    assert not bad, f"chars not in vocab: {bad}"
    # split BY LINE (shared entities across splits -> generalization is possible)
    lines = [ln for ln in NEW_WORLD.strip().split("\n") if ln]
    g = torch.Generator().manual_seed(3)
    perm = torch.randperm(len(lines), generator=g).tolist()
    cut = int(len(lines) * 0.75)
    store_lines = [lines[i] for i in perm[:cut]]
    eval_lines = [lines[i] for i in perm[cut:]]
    nw_store = [stoi[c] for c in "\n".join(store_lines) + "\n"]
    nw_eval = [stoi[c] for c in "\n".join(eval_lines) + "\n"]
    print(f"new world: {len(lines)} lines -> {len(store_lines)} store / {len(eval_lines)} held-out")

    torch.manual_seed(1337)
    model = GPT(GPTConfig(block_size=args.block, vocab_size=65, n_layer=4,
                          n_head=4, n_embd=128, dropout=0.0, bias=False)).to(device)
    train_cortex(model, device, args.iters, args.block, args.bs)
    sh_val = list(np.memmap(os.path.join(DATA, "val.bin"), dtype=np.uint16, mode="r")[:8000].astype(np.int64))

    def with_memory(m, ids_store):
        mem = build_memory(m, ids_store, args.block, device, stride=args.stride)
        ds = mem_dscale(mem, args.k)
        return dict(mem=mem, lam=args.lam, k=args.k, dscale=ds, temp=args.temp_frac * ds), ds

    def row(name, m, kw=None):
        return (name,
                eval_bpc(m, nw_store, args.block, device, **(kw or {})),
                eval_bpc(m, nw_eval, args.block, device, **(kw or {})),
                eval_bpc(m, sh_val, args.block, device, **(kw or {})))

    rows = []
    # 1) frozen cortex
    rows.append(row("frozen cortex (base)", model))
    sh_base = rows[-1][3]; rec_base = rows[-1][1]; gen_base = rows[-1][2]

    # 2) + MEMORY (tuned fast path)
    t = time.time(); kw, ds = with_memory(model, nw_store); mem_t = time.time() - t
    rows.append(row("+ MEMORY (fast path)", model, kw))

    # 3) CONSOLIDATE (interleaved replay into slow weights)
    cons = copy.deepcopy(model)
    cons_t = train_consolidate(cons, nw_store, args.block, args.bs, device,
                               args.cons_steps, args.cons_lr, args.replay_ratio)
    rows.append(row("consolidated cortex", cons))

    # 4) CONSOLIDATE + MEMORY (full HFCL)
    kw2, _ = with_memory(cons, nw_store)
    rows.append(row("consolidated + MEMORY", cons, kw2))

    # 5) naive FINE-TUNE (new world only, no replay)
    ft = copy.deepcopy(model)
    ft_t = train_consolidate(ft, nw_store, args.block, args.bs, device,
                             args.ft_steps, args.cons_lr, replay_ratio=0.0)
    rows.append(row("fine-tune (no replay)", ft))

    print(f"\n(gate dscale={ds:.2f}  temp={args.temp_frac*ds:.2f}  lam_max={args.lam}  "
          f"stride={args.stride}  mem_build={mem_t*1000:.0f}ms  consolidate={cons_t:.1f}s)")
    print("\n================ RESULTS (bits/char, lower = better) ================")
    print(f"{'method':24s} {'NEW recall':>11s} {'NEW gen':>9s} {'Shakespeare':>12s}")
    for nm, rec, gen, sh in rows:
        flag = "  <-- FORGETS" if sh - sh_base > 0.3 else ""
        print(f"{nm:24s} {rec:11.3f} {gen:9.3f} {sh:12.3f}{flag}")
    print(f"\n  baselines:  recall {rec_base:.3f}  gen {gen_base:.3f}  shakespeare {sh_base:.3f}")
    print("  goal: lower recall AND lower gen, with shakespeare ~unchanged.")


if __name__ == "__main__":
    main()
