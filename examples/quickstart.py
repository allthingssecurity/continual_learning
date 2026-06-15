"""
Quickstart (no downloads): the core continual-memory mechanisms on synthetic data.

Shows, in ~1 second:
  1. one-shot delta write into a fast-weight memory (no backprop)
  2. surprise-gated writes (only learn the surprising)
  3. sparse (FlyHash) keys hold more memories before interference than dense keys
Run:  python examples/quickstart.py
"""
import os, sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import make_projection, flyhash, AssocMemory, surprise_gate

torch.manual_seed(0)

print("1) ONE-SHOT delta write (no gradients)")
key = F.normalize(torch.randn(1, 32), dim=-1)
mem = AssocMemory(n_classes=5, key_dim=32, eta=3.0)
print(f"   before write: predicts class {mem.predict(key).item()}")
mem.write(key, torch.tensor([3]))                      # teach: this context -> class 3
print(f"   after  write: predicts class {mem.predict(key).item()}  (learned in 1 step)\n")

print("2) SURPRISE-GATED writes (event-triggered plasticity)")
probs = torch.tensor([[0.95, 0.05],     # already known -> low surprise -> skip
                      [0.50, 0.50]])     # novel        -> high surprise -> write
gate = surprise_gate(probs, torch.tensor([0, 1]), theta=0.5)
print(f"   write? {gate.tolist()}  (skip the known, learn the novel)\n")

print("3) SPARSE key vs DENSE key — memory capacity (cross-talk margin, higher=better)")
N, dim = 200, 64
basis = torch.randn(8, dim)
h = torch.randn(N, 8) @ basis + 0.3 * torch.randn(N, dim)    # correlated, like real features
R = make_projection(dim, 2048, seed=2)
for name, k in [("dense ", F.normalize(h, dim=-1)), ("fly   ", flyhash(h, R, k=16))]:
    G = k @ k.t()
    off = G - torch.diag(G.diag())
    margin = (G.diag() - off.max(1).values).mean().item()
    print(f"   {name} key: recall margin {margin:.2f}  over {N} superposed memories")
print("\n   -> sparse keys collide less (bigger margin), so the same matrix holds far more.")
