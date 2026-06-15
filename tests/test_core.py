"""
Fast unit tests for the core mechanisms (no model downloads; runs in seconds).
Run:  pytest -q   (or)   python tests/test_core.py
"""
import os, sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import make_projection, flyhash, AssocMemory, KNNStore, surprise_gate

torch.manual_seed(0)


def test_flyhash_is_sparse():
    R = make_projection(64, 512, seed=1)
    h = torch.randn(10, 64)
    code = flyhash(h, R, k=16)
    # exactly k nonzeros per row
    assert (code != 0).sum(1).tolist() == [16] * 10


def test_flyhash_more_orthogonal_than_dense():
    R = make_projection(64, 512, seed=1)
    h = torch.randn(40, 64)
    dense = F.normalize(h, dim=-1)
    fly = flyhash(h, R, k=16)

    def mean_offdiag_abs_cos(x):
        g = x @ x.t()
        n = g.size(0)
        return (g.abs().sum() - g.diag().abs().sum()) / (n * (n - 1))

    # sparse codes collide far less than the dense (correlated) keys
    assert mean_offdiag_abs_cos(fly) < 0.5 * mean_offdiag_abs_cos(dense)


def test_flyhash_higher_capacity():
    """Capacity is limited by cross-talk between superposed memories. The recall margin
       (self-similarity minus the best competing key) is much larger for sparse keys,
       so the same-size matrix holds far more before memories collide."""
    N, dim = 200, 64
    basis = torch.randn(8, dim)
    h = torch.randn(N, 8) @ basis + 0.3 * torch.randn(N, dim)   # correlated, like real features
    R = make_projection(dim, 2048, seed=2)

    def margin(key):
        G = key @ key.t()
        off = G - torch.diag(G.diag())
        return (G.diag() - off.max(1).values).mean().item()

    fly_m = margin(flyhash(h, R, k=16))
    dense_m = margin(F.normalize(h, dim=-1))
    assert fly_m > dense_m * 1.5      # sparse keys collide far less -> higher capacity


def test_assoc_one_shot_write():
    """A single delta write makes the right class win for that key."""
    key = F.normalize(torch.randn(1, 32), dim=-1)
    m = AssocMemory(5, 32, eta=3.0)
    m.write(key, torch.tensor([3]))
    assert m.predict(key).item() == 3


def test_knn_recall_and_gate():
    store = KNNStore()
    keys = F.normalize(torch.randn(20, 48), dim=-1)
    vals = torch.arange(20)
    store.add(keys, vals)
    # exact retrieval
    assert store.retrieve(keys[5:6])[0].item() == 5
    # gate: near a stored key -> high; random far point -> lower
    near = store.gate(keys[5:6], scale=0.5).item()
    far = store.gate(F.normalize(torch.randn(1, 48), dim=-1), scale=0.5).item()
    assert near > far


def test_surprise_gate_event_triggered():
    # token 0 is confidently predicted (low surprise); token 1 is not (high surprise)
    probs = torch.tensor([[0.95, 0.05], [0.5, 0.5]])
    targets = torch.tensor([0, 1])
    gate = surprise_gate(probs, targets, theta=0.5)   # 0.5 nats
    assert gate.tolist() == [False, True]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn(); print(f"PASS {fn.__name__}")
    print(f"\nall {len(fns)} tests passed")
