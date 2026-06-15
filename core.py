"""
core.py — the substrate-level mechanisms of the Cortico-Hippocampal continual learner,
standalone (pure PyTorch, no LLM dependency) so they can be unit-tested in milliseconds.

Pieces:
  make_projection / flyhash : sparse high-dim "sketch" key (decorrelates -> high capacity)
  AssocMemory               : fast-weight associative memory with a one-shot delta write
  KNNStore                  : episodic memory with similarity gate (the kNN-LM substrate)
  surprise_gate             : event-trigger for writes (only learn what is surprising)

These are the exact mechanisms used by the LLM experiments (sgfw.py, qwen_*.py, capacity.py),
extracted from the model so the algorithm itself can be tested in isolation.
"""
import torch
import torch.nn.functional as F


def make_projection(in_dim, m, density=0.1, seed=0):
    """Sparse random projection R (m x in_dim) with ~density fraction of +-1 entries.
       This is the fly-olfaction / FlyHash LSH projection."""
    g = torch.Generator().manual_seed(seed)
    mask = (torch.rand(m, in_dim, generator=g) < density).float()
    sign = 2 * (torch.rand(m, in_dim, generator=g) < 0.5).float() - 1
    return mask * sign


def flyhash(h, R, k):
    """Sparse high-dim code of h: project then winner-take-all (top-k -> 1), L2-normalize.
       Sparse codes are near-orthogonal -> superposed memories collide far less."""
    z = F.normalize(h, dim=-1) @ R.t()
    idx = z.topk(k, dim=-1).indices
    code = torch.zeros_like(z).scatter_(-1, idx, 1.0)
    return F.normalize(code, dim=-1)


class AssocMemory:
    """Fast-weight associative memory: logits = base + W @ key. Written by a ONE-SHOT
       local delta rule (no backprop, no optimizer loop):  dW = eta (onehot(y) - p) key^T."""
    def __init__(self, n_classes, key_dim, eta=1.0, device="cpu"):
        self.W = torch.zeros(n_classes, key_dim, device=device)
        self.eta = eta

    def write(self, key, y, base=None):
        base = torch.zeros(key.size(0), self.W.size(0), device=key.device) if base is None else base
        p = torch.softmax(base + key @ self.W.t(), dim=-1)
        onehot = F.one_hot(y, self.W.size(0)).float()
        self.W += self.eta * (onehot - p).t() @ key

    def logits(self, key, base=None):
        out = key @ self.W.t()
        return out if base is None else base + out

    def predict(self, key, base=None):
        return self.logits(key, base).argmax(-1)


class KNNStore:
    """Episodic memory: store (key -> value) and retrieve by similarity, with a distance gate."""
    def __init__(self, device="cpu"):
        self.K = None
        self.V = None

    def add(self, key, value):
        k = F.normalize(key, dim=-1)
        self.K = k if self.K is None else torch.cat([self.K, k])
        self.V = value if self.V is None else torch.cat([self.V, value])

    def size(self):
        return 0 if self.V is None else self.V.numel()

    def retrieve(self, q, k=1):
        q = F.normalize(q, dim=-1)
        d = torch.cdist(q, self.K)
        idx = d.topk(min(k, self.K.size(0)), largest=False).indices
        return self.V[idx[:, 0]]

    def gate(self, q, scale):
        """Returns ~1 when q is close to a stored key, ~0 when far (protects out-of-domain)."""
        q = F.normalize(q, dim=-1)
        dmin = torch.cdist(q, self.K).min(1).values
        return torch.exp(-dmin / max(scale, 1e-6))


def surprise_gate(probs, targets, theta):
    """Event-triggered plasticity: True where the model is surprised (-log p(target) > theta)."""
    nll = -torch.log(probs.gather(1, targets[:, None]).clamp_min(1e-9)).squeeze(1)
    return nll > theta
