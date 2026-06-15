"""Profile the PC step: where does the time go, and how does it scale with T and depth?"""
import os, sys, time, argparse
import torch
sys.path.insert(0, os.path.dirname(__file__))
from gpt_lphl import build, get_batch, pc_step, embed, pc_energy, set_param_grad


def timed(fn, n, device):
    # warmup
    for _ in range(3):
        fn()
    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    if device.type == "mps":
        torch.mps.synchronize()
    return 1000 * (time.time() - t0) / n   # ms


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device = {device}\n")

    class A:
        block_size, batch_size = 64, 32
        n_head, n_embd, lr = 4, 128, 1e-3
        beta_out, grad_clip, infer_lr = 1.0, 1.0, 0.3
    args = A()

    # ---- backprop step cost (reference) ----
    for L in [4, 8, 12]:
        args.n_layer = L
        m = build(args, device)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        x, y = get_batch("train", args.block_size, args.batch_size, device)

        def bp():
            opt.zero_grad(set_to_none=True)
            _, loss = m(x, y)
            loss.backward()
            opt.step()
        bp_ms = timed(bp, 20, device)

        # ---- PC step cost vs T ----
        print(f"\n=== depth L={L} ===")
        print(f"  backprop step:           {bp_ms:7.1f} ms   (fwd+bwd, ~2 passes)")
        for T in [1, 4, 8, 16, 32]:
            def pc():
                pc_step(m, x, y, opt, T, args.infer_lr, args.beta_out, args.grad_clip)
            pc_ms = timed(pc, 10, device)
            print(f"  PC step T={T:<3d}:            {pc_ms:7.1f} ms   "
                  f"({pc_ms/bp_ms:5.1f}x backprop,  {pc_ms/max(T,1):5.1f} ms/inference-step)")


if __name__ == "__main__":
    main()
