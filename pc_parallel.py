"""
Layer-parallel PC inference: exploit that, given value nodes, all blocks are independent.

Sequential version: for l in blocks: pred_l = block_l(z_{l-1})        # L kernel launches
Parallel version  : preds = vmap(block)(stacked_params, stacked_inputs) # 1 batched call

Both compute the SAME thing; the parallel one runs all layers at once.
We benchmark per-inference-step cost vs depth to see whether parallelism flattens it.
"""
import os, sys, time, torch
import torch.nn.functional as F
from torch.func import stack_module_state, functional_call, vmap
sys.path.insert(0, os.path.dirname(__file__))
from gpt_lphl import build, get_batch, embed


def make_parallel_predict(model):
    blocks = list(model.transformer.h)
    base = blocks[0]

    def predict_all(Zin):
        # Zin: (L, B, T, C) -- input to each block. Returns (L, B, T, C) predictions.
        params, buffers = stack_module_state(blocks)
        return vmap(lambda p, b, x: functional_call(base, (p, b), (x,)))(params, buffers, Zin)
    return predict_all


def seq_predict(model, Zin):
    blocks = list(model.transformer.h)
    return torch.stack([blocks[l](Zin[l]) for l in range(len(blocks))])


def timed(fn, n, device):
    for _ in range(3):
        fn()
    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    if device.type == "mps":
        torch.mps.synchronize()
    return 1000 * (time.time() - t0) / n


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device = {device}")
    print("per-inference-step cost (one prediction sweep over all layers):\n")
    print(f"{'depth L':>8s} {'sequential':>12s} {'parallel(vmap)':>16s} {'speedup':>9s}")

    class A:
        block_size, batch_size, n_head, n_embd, lr = 64, 32, 4, 128, 1e-3
    args = A()
    for L in [4, 8, 12, 24]:
        args.n_layer = L
        m = build(args, device)
        z0 = embed(m, get_batch("train", args.block_size, args.batch_size, device)[0])
        Zin = z0.unsqueeze(0).repeat(L, 1, 1, 1).contiguous()
        par = make_parallel_predict(m)

        seq_ms = timed(lambda: seq_predict(m, Zin), 20, device)
        par_ms = timed(lambda: par(Zin), 20, device)
        print(f"{L:8d} {seq_ms:10.2f}ms {par_ms:14.2f}ms {seq_ms/par_ms:8.2f}x")


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    main()
