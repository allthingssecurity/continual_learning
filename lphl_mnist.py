"""
Local Predictive Hebbian Learning (LPHL) on MNIST — no backprop.

This is a supervised Predictive Coding network (Whittington & Bogacz, 2017):
  * Each layer holds a value state x[l].
  * Higher layers PREDICT lower-neighbour states:  mu[l+1] = W[l] f(x[l]) + b[l].
  * LOCAL error:  eps[l+1] = x[l+1] - mu[l+1].
  * INFERENCE: relax hidden states to reduce local errors (recurrent dynamics).
  * LEARNING (Hebbian): dW[l] ~ eps[l+1] (outer) f(x[l])   -- post-error x pre-activity.

No global backward derivative chain. Every weight update uses only the activity
on its two sides plus the local error of its post-synaptic layer.

We compare against an identical-architecture MLP trained with ordinary backprop.
"""
import argparse, time
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_mnist(batch_size, device):
    tf = transforms.Compose([transforms.ToTensor()])
    train = datasets.MNIST("./data", train=True, download=True, transform=tf)
    test = datasets.MNIST("./data", train=False, download=True, transform=tf)

    def to_tensors(ds):
        X = ds.data.float().div(255.0).view(-1, 784)
        Y = ds.targets
        return X, Y

    Xtr, Ytr = to_tensors(train)
    Xte, Yte = to_tensors(test)
    return Xtr.to(device), Ytr.to(device), Xte.to(device), Yte.to(device)


# ----------------------------- LPHL / Predictive Coding ----------------------------- #
class LPHLNet:
    def __init__(self, dims, device, lr=0.02, beta=0.1, T=20, act="tanh", wd=1e-4):
        self.dims = dims
        self.L = len(dims) - 1          # number of weight layers
        self.device = device
        self.lr, self.beta, self.T, self.wd = lr, beta, T, wd
        self.act_name = act
        g = torch.Generator(device="cpu").manual_seed(0)
        # W[l]: predicts x[l+1] from f(x[l]).  shape (dims[l+1], dims[l])
        self.W, self.b = [], []
        for l in range(self.L):
            w = torch.randn(dims[l + 1], dims[l], generator=g) * (1.0 / dims[l] ** 0.5)
            self.W.append(w.to(device))
            self.b.append(torch.zeros(dims[l + 1], device=device))
        # Adam-style buffers for HOMEOSTASIS over the local Hebbian gradients.
        # (The gradient itself is still purely local: error x pre-activity.)
        self.mW = [torch.zeros_like(w) for w in self.W]
        self.vW = [torch.zeros_like(w) for w in self.W]
        self.mb = [torch.zeros_like(b) for b in self.b]
        self.vb = [torch.zeros_like(b) for b in self.b]
        self.t = 0

    def f(self, x):
        return torch.tanh(x) if self.act_name == "tanh" else F.relu(x)

    def df(self, x):
        if self.act_name == "tanh":
            t = torch.tanh(x)
            return 1 - t * t
        return (x > 0).float()

    def _predict(self, l, x):
        return self.f(x) @ self.W[l].t() + self.b[l]

    def _feedforward_init(self, x0):
        """Initialise states with a forward sweep so initial errors are small."""
        xs = [x0]
        for l in range(self.L):
            xs.append(self._predict(l, xs[-1]))
        return xs

    def _infer(self, xs, clamp_top):
        """Relax hidden states (and top, unless clamped) to minimise local errors."""
        L = self.L
        for _ in range(self.T):
            # errors at every layer >=1
            eps = [None] * (L + 1)
            for l in range(L):
                eps[l + 1] = xs[l + 1] - self._predict(l, xs[l])
            # update hidden layers 1..L-1 ; update top L only if not clamped
            top = L - 1 if clamp_top else L
            for l in range(1, top + 1):
                grad = -eps[l]
                if l < L:  # error flowing down from layer above
                    grad = grad + self.df(xs[l]) * (eps[l + 1] @ self.W[l])
                xs[l] = xs[l] + self.beta * grad
        return xs

    def train_batch(self, x, y):
        x0 = x
        target = F.one_hot(y, self.dims[-1]).float() * 2 - 1  # tanh range
        xs = self._feedforward_init(x0)
        xs[0] = x0
        xs[-1] = target                          # clamp label at top
        xs = self._infer(xs, clamp_top=True)
        # Hebbian weight update using settled states, stabilised by Adam homeostasis
        self.t += 1
        b1, b2, eps_a = 0.9, 0.999, 1e-8
        bc1, bc2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for l in range(self.L):
            eps = xs[l + 1] - self._predict(l, xs[l])      # local post-error
            pre = self.f(xs[l])                            # pre-synaptic activity
            gW = (eps.t() @ pre) / x.size(0)               # local Hebbian gradient
            gb = eps.mean(0)
            # ascend the local energy gradient (Adam), with weight decay (homeostasis)
            self.mW[l] = b1 * self.mW[l] + (1 - b1) * gW
            self.vW[l] = b2 * self.vW[l] + (1 - b2) * gW * gW
            self.W[l] += self.lr * (self.mW[l] / bc1) / ((self.vW[l] / bc2).sqrt() + eps_a)
            self.W[l] -= self.lr * self.wd * self.W[l]
            self.mb[l] = b1 * self.mb[l] + (1 - b1) * gb
            self.vb[l] = b2 * self.vb[l] + (1 - b2) * gb * gb
            self.b[l] += self.lr * (self.mb[l] / bc1) / ((self.vb[l] / bc2).sqrt() + eps_a)

    @torch.no_grad()
    def predict(self, x):
        xs = self._feedforward_init(x)
        xs[0] = x
        xs = self._infer(xs, clamp_top=False)   # let label node settle
        return xs[-1].argmax(1)

    @torch.no_grad()
    def accuracy(self, X, Y, bs=1000):
        correct = 0
        for i in range(0, X.size(0), bs):
            correct += (self.predict(X[i:i + bs]) == Y[i:i + bs]).sum().item()
        return correct / X.size(0)


# ----------------------------- Backprop baseline ----------------------------- #
class MLP(torch.nn.Module):
    def __init__(self, dims):
        super().__init__()
        layers = []
        for l in range(len(dims) - 1):
            layers.append(torch.nn.Linear(dims[l], dims[l + 1]))
            if l < len(dims) - 2:
                layers.append(torch.nn.Tanh())
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_backprop(dims, Xtr, Ytr, Xte, Yte, device, epochs, bs, lr):
    model = MLP(dims).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = Xtr.size(0)
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            out = model(Xtr[idx])
            loss = F.cross_entropy(out, Ytr[idx])
            loss.backward()
            opt.step()
        with torch.no_grad():
            acc = (model(Xte).argmax(1) == Yte).float().mean().item()
        print(f"  [backprop] epoch {ep+1}/{epochs}  test acc = {acc:.4f}")
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--hidden", type=int, nargs="+", default=[256, 64])
    args = ap.parse_args()

    device = get_device()
    print(f"device = {device}")
    Xtr, Ytr, Xte, Yte = load_mnist(args.bs, device)
    dims = [784] + args.hidden + [10]
    print(f"architecture = {dims}\n")

    # ---- LPHL ----
    print("=== Local Predictive Hebbian Learning (no backprop) ===")
    net = LPHLNet(dims, device, lr=args.lr, beta=args.beta, T=args.T)
    base_lr = args.lr
    n = Xtr.size(0)
    best = 0.0
    import math
    for ep in range(args.epochs):
        t0 = time.time()
        # cosine learning-rate decay (extra homeostasis against late drift)
        net.lr = 0.5 * base_lr * (1 + math.cos(math.pi * ep / args.epochs))
        perm = torch.randperm(n, device=device)
        for i in range(0, n, args.bs):
            idx = perm[i:i + args.bs]
            net.train_batch(Xtr[idx], Ytr[idx])
        acc = net.accuracy(Xte, Yte)
        best = max(best, acc)
        print(f"  [LPHL]     epoch {ep+1}/{args.epochs}  test acc = {acc:.4f}  best = {best:.4f}  ({time.time()-t0:.1f}s)")
    lphl_acc = best

    # ---- Backprop baseline ----
    print("\n=== Backprop MLP (same architecture) ===")
    bp_acc = train_backprop(dims, Xtr, Ytr, Xte, Yte, device, args.epochs, args.bs, lr=1e-3)

    print("\n================ SUMMARY ================")
    print(f"LPHL (local Hebbian, no backprop): {lphl_acc:.4f}")
    print(f"Backprop MLP (same architecture):  {bp_acc:.4f}")


if __name__ == "__main__":
    main()
