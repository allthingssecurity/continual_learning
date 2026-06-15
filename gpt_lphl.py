"""
Apply Local Predictive Hebbian Learning (predictive coding) to nanoGPT.

Same GPT architecture, two training methods, head to head on shakespeare_char:
  * BACKPROP  : ordinary loss.backward() through the whole stack.
  * LPHL / PC : the residual stream after each block is a VALUE NODE z_l.
                Each block PREDICTS the next: zhat_l = z_{l-1} + Block(z_{l-1}).
                Local error  e_l = z_l - zhat_l.
                INFERENCE : relax z_1..z_L to minimise total prediction energy.
                LEARNING  : update each block's params from its LOCAL error only.

Why this is "no backprop": each block's weight gradient comes only from the
energy term ||z_l - f_l(z_{l-1})||^2, which contains that block's params and no
others -> the gradient is local. No error is propagated across blocks by a
backward chain; cross-layer credit assignment happens through the iterative
relaxation of the value nodes z. (Salvatori/Millidge, "PC trains arbitrary graphs".)
"""
import os, sys, time, math, argparse, pickle
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "nanoGPT"))
from model import GPT, GPTConfig

DATA = os.path.join(os.path.dirname(__file__), "nanoGPT/data/shakespeare_char")


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_batch(split, block_size, batch_size, device):
    data = np.memmap(os.path.join(DATA, f"{split}.bin"), dtype=np.uint16, mode="r")
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def eval_loss(model, block_size, batch_size, device, iters=20):
    model.eval()
    losses = []
    for split in ["train", "val"]:
        ls = []
        for _ in range(iters):
            x, y = get_batch(split, block_size, batch_size, device)
            _, loss = model(x, y)
            ls.append(loss.item())
        losses.append(sum(ls) / len(ls))
    model.train()
    return losses[0], losses[1]


# ----------------------------- LPHL / Predictive Coding step ----------------------------- #
def set_param_grad(model, flag):
    for p in model.parameters():
        p.requires_grad_(flag)


def embed(model, idx):
    b, t = idx.size()
    pos = torch.arange(0, t, dtype=torch.long, device=idx.device)
    tok = model.transformer.wte(idx)
    pos_e = model.transformer.wpe(pos)
    return model.transformer.drop(tok + pos_e)


def pc_energy(model, idx, zs, targets, beta_out):
    """Total energy = mean prediction error over blocks + beta_out * output CE."""
    blocks = model.transformer.h
    z0 = embed(model, idx)
    prev = z0
    E_pred = 0.0
    for l, blk in enumerate(blocks):
        pred = blk(prev)                       # residual prediction of z_l
        E_pred = E_pred + ((zs[l] - pred) ** 2).mean()
        prev = zs[l]
    xL = model.transformer.ln_f(zs[-1])
    logits = model.lm_head(xL)
    ce = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
    return E_pred + beta_out * ce, ce


def pc_step(model, idx, targets, optimizer, T, infer_lr, beta_out, grad_clip=1.0):
    blocks = model.transformer.h

    # 1) feedforward init of value nodes (small initial errors -> fast inference)
    with torch.no_grad():
        x = embed(model, idx)
        zs = []
        for blk in blocks:
            x = blk(x)
            zs.append(x.clone())
    zs = [z.detach().requires_grad_(True) for z in zs]

    # 2) INFERENCE: relax value nodes, params frozen (no param graph -> cheap)
    set_param_grad(model, False)
    for _ in range(T):
        E, _ = pc_energy(model, idx, zs, targets, beta_out)
        grads = torch.autograd.grad(E, zs)
        with torch.no_grad():
            for z, g in zip(zs, grads):
                z -= infer_lr * g
    set_param_grad(model, True)

    # 3) LEARNING: single local update of params at the settled state
    zs = [z.detach() for z in zs]
    optimizer.zero_grad(set_to_none=True)
    E, ce = pc_energy(model, idx, zs, targets, beta_out)
    E.backward()                      # grads are local: each block sees only its own error term
    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return ce.item()


def lr_at(it, args):
    warmup = max(1, args.iters // 20)
    if it < warmup:
        return args.lr * it / warmup
    prog = (it - warmup) / max(1, args.iters - warmup)
    return args.lr * 0.1 + 0.5 * args.lr * 0.9 * (1 + math.cos(math.pi * prog))


def train_pc(model, optimizer, args, device):
    print("\n=== LPHL / Predictive Coding (local, no cross-layer backprop) ===")
    model.train()
    hist, train_t = [], 0.0
    for it in range(1, args.iters + 1):
        for g in optimizer.param_groups:
            g["lr"] = lr_at(it, args)
        x, y = get_batch("train", args.block_size, args.batch_size, device)
        t0 = time.time()
        ce = pc_step(model, x, y, optimizer, args.T, args.infer_lr, args.beta_out, args.grad_clip)
        if device.type == "mps":
            torch.mps.synchronize()
        train_t += time.time() - t0
        if it % args.eval_int == 0 or it == 1:
            tr, va = eval_loss(model, args.block_size, args.batch_size, device)
            hist.append((it, train_t, tr, va))
            print(f"  [PC]  iter {it:4d}/{args.iters}  train {tr:.3f}  val {va:.3f}  "
                  f"(local CE {ce:.3f})  {train_t:.1f}s")
    tr, va = eval_loss(model, args.block_size, args.batch_size, device)
    return (tr, va), train_t, hist


# ----------------------------- Backprop baseline ----------------------------- #
def train_bp(model, optimizer, args, device):
    print("\n=== Backprop (same model) ===")
    model.train()
    hist, train_t = [], 0.0
    for it in range(1, args.iters + 1):
        for g in optimizer.param_groups:
            g["lr"] = lr_at(it, args)
        x, y = get_batch("train", args.block_size, args.batch_size, device)
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        if device.type == "mps":
            torch.mps.synchronize()
        train_t += time.time() - t0
        if it % args.eval_int == 0 or it == 1:
            tr, va = eval_loss(model, args.block_size, args.batch_size, device)
            hist.append((it, train_t, tr, va))
            print(f"  [BP]  iter {it:4d}/{args.iters}  train {tr:.3f}  val {va:.3f}  {train_t:.1f}s")
    tr, va = eval_loss(model, args.block_size, args.batch_size, device)
    return (tr, va), train_t, hist


def sample(model, device, n=300):
    meta = pickle.load(open(os.path.join(DATA, "meta.pkl"), "rb"))
    itos = meta["itos"]
    model.eval()
    idx = torch.zeros((1, 1), dtype=torch.long, device=device)
    out = model.generate(idx, n, temperature=0.8, top_k=40)[0].tolist()
    return "".join(itos[i] for i in out)


def build(args, device):
    cfg = GPTConfig(block_size=args.block_size, vocab_size=65, n_layer=args.n_layer,
                    n_head=args.n_head, n_embd=args.n_embd, dropout=0.0, bias=False)
    return GPT(cfg).to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bp", "pc", "both"], default="both")
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--eval_int", type=int, default=250)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--block_size", type=int, default=64)
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--n_embd", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--T", type=int, default=12)         # PC inference steps
    ap.add_argument("--infer_lr", type=float, default=0.5)
    ap.add_argument("--beta_out", type=float, default=1.0)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    args = ap.parse_args()

    device = get_device()
    print(f"device = {device}  arch = L{args.n_layer} H{args.n_head} D{args.n_embd} "
          f"ctx{args.block_size}  iters={args.iters}")

    tokens_per_iter = args.batch_size * args.block_size
    R = {}
    if args.mode in ("bp", "both"):
        torch.manual_seed(1337)
        m = build(args, device)
        opt = torch.optim.AdamW(m.parameters(), lr=args.lr, betas=(0.9, 0.99))
        (tr, va), tt, hist = train_bp(m, opt, args, device)
        R["backprop"] = dict(tr=tr, va=va, t=tt, hist=hist, sample=sample(m, device))
        print("\n--- backprop sample ---\n" + R["backprop"]["sample"] + "\n")

    if args.mode in ("pc", "both"):
        torch.manual_seed(1337)
        m = build(args, device)
        opt = torch.optim.AdamW(m.parameters(), lr=args.lr, betas=(0.9, 0.99))
        (tr, va), tt, hist = train_pc(m, opt, args, device)
        R["LPHL/PC"] = dict(tr=tr, va=va, t=tt, hist=hist, sample=sample(m, device))
        print("\n--- LPHL/PC sample ---\n" + R["LPHL/PC"]["sample"] + "\n")

    def bpc(ce):  # bits per character
        return ce / math.log(2)

    print("\n================ TIME vs QUALITY (equal iterations) ================")
    print(f"{'method':12s} {'iters':>6s} {'total s':>9s} {'ms/iter':>9s} "
          f"{'tok/s':>9s} {'val CE':>8s} {'bits/ch':>8s}")
    for k, r in R.items():
        ms = 1000 * r["t"] / args.iters
        toks = tokens_per_iter * args.iters / r["t"]
        print(f"{k:12s} {args.iters:6d} {r['t']:9.1f} {ms:9.1f} "
              f"{toks:9.0f} {r['va']:8.3f} {bpc(r['va']):8.3f}")

    if len(R) == 2:
        bp, pc = R["backprop"], R["LPHL/PC"]
        print(f"\nPC is {pc['t']/bp['t']:.1f}x slower per run and "
              f"{(1000*pc['t']/args.iters)/(1000*bp['t']/args.iters):.1f}x slower per update.")
        # equal-WALL-CLOCK view: where was backprop at PC's finish time?
        budget = pc["t"]
        bp_at = [(it, va) for (it, tt, _, va) in bp["hist"] if tt <= budget]
        if bp_at:
            it_b, va_b = bp_at[-1]
            print(f"\n================ EQUAL TIME BUDGET ({budget:.0f}s) ================")
            print(f"  backprop reached val {va_b:.3f} (bits/ch {bpc(va_b):.3f}) "
                  f"in ~{it_b} iters")
            print(f"  LPHL/PC  reached val {pc['va']:.3f} (bits/ch {bpc(pc['va']):.3f}) "
                  f"in {args.iters} iters")
            print(f"  => at equal compute, backprop is ahead by {pc['va']-va_b:.3f} nats")


if __name__ == "__main__":
    main()
