"""
HFCL: Hippocampal Fast Contextual Learning  (the fast/slow reset).

Goal is NOT "no backprop". Goal is: learn fast from few examples, without
destructive retraining.

  * SLOW CORTEX  : a Conv-4 encoder, pretrained once with an episodic
                   (prototypical) objective -> good general representations / priors.
  * FAST HIPPOCAMPUS : episodic memory. Adapting to NEW classes = store a few
                   embeddings. No gradient steps. One forward pass.

We compare, on HELD-OUT Omniglot classes the encoder never saw:
  1. prototype memory   (HFCL fast path: store support, classify by nearest mean)
  2. fast-weights       (Hebbian associative matrix  A = sum v k^T ; read A q)   [sec 5]
  3. fine-tune head     (the "rewrite weights every time" approach: SGD on support)
  4. random-encoder proto (ablation: no slow pretraining -> shows priors matter) [sec 12]

Metrics: few-shot accuracy, ADAPTATION wall-clock, inference latency.
Then a CONTINUAL-LEARNING test for catastrophic FORGETTING: memory vs fine-tuning.
"""
import os, sys, time, math, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ----------------------------- data ----------------------------- #
def load_by_class(background, device):
    tf = transforms.Compose([transforms.Resize((28, 28)), transforms.ToTensor()])
    ds = torchvision.datasets.Omniglot(root="./data", background=background, download=False, transform=tf)
    by = {}
    for img, lab in ds:
        by.setdefault(lab, []).append(img)
    classes = sorted(by)
    # stack each class -> (n_img, 1, 28, 28)
    return [torch.stack(by[c]).to(device) for c in classes]


# ----------------------------- encoder (slow cortex) ----------------------------- #
class ConvEncoder(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(), nn.MaxPool2d(2))
        self.net = nn.Sequential(block(1, 64), block(64, 64), block(64, 64), block(64, dim))

    def forward(self, x):
        return self.net(x).flatten(1)   # (B, dim)  [28->14->7->3->1]


def sample_episode(data, n_way, k_shot, q_query, gen):
    cls = torch.randperm(len(data), generator=gen)[:n_way]
    sup, qry = [], []
    for c in cls:
        imgs = data[c]
        idx = torch.randperm(imgs.size(0), generator=gen)[:k_shot + q_query]
        sup.append(imgs[idx[:k_shot]])
        qry.append(imgs[idx[k_shot:k_shot + q_query]])
    return torch.stack(sup), torch.stack(qry)   # (N,K,1,28,28), (N,Q,1,28,28)


def prototypical_loss(enc, sup, qry, n_way, k_shot):
    N, K = n_way, k_shot
    Q = qry.size(1)
    ze = enc(sup.view(N * K, 1, 28, 28)).view(N, K, -1).mean(1)        # prototypes (N, d)
    zq = enc(qry.view(N * Q, 1, 28, 28))                              # (N*Q, d)
    dist = torch.cdist(zq, ze)                                        # (N*Q, N)
    logits = -dist
    target = torch.arange(N, device=sup.device).repeat_interleave(Q)
    loss = F.cross_entropy(logits, target)
    acc = (logits.argmax(1) == target).float().mean().item()
    return loss, acc


def pretrain(enc, data, device, episodes, n_way=20, k_shot=5, q_query=5, lr=1e-3):
    print(f"\n=== slow-cortex pretraining: {episodes} episodes ({n_way}-way {k_shot}-shot) ===")
    opt = torch.optim.Adam(enc.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(0)
    enc.train()
    t0 = time.time()
    run = 0.0
    for ep in range(1, episodes + 1):
        sup, qry = sample_episode(data, n_way, k_shot, q_query, gen)
        opt.zero_grad()
        loss, acc = prototypical_loss(enc, sup, qry, n_way, k_shot)
        loss.backward()
        opt.step()
        run += acc
        if ep % 500 == 0:
            print(f"  episode {ep:5d}/{episodes}  train acc {run/500:.3f}  {time.time()-t0:.0f}s")
            run = 0.0
    enc.eval()


# ----------------------------- cache embeddings of held-out classes ----------------------------- #
@torch.no_grad()
def embed_all(enc, data, device):
    return [enc(imgs) for imgs in data]   # list of (n_img, d)


def sample_emb_episode(emb, n_way, k_shot, q_query, gen):
    cls = torch.randperm(len(emb), generator=gen)[:n_way]
    sup, qry, qlab = [], [], []
    for i, c in enumerate(cls):
        e = emb[c]
        idx = torch.randperm(e.size(0), generator=gen)[:k_shot + q_query]
        sup.append(e[idx[:k_shot]])
        qry.append(e[idx[k_shot:k_shot + q_query]])
        qlab.append(torch.full((q_query,), i))
    return torch.stack(sup), torch.cat(qry), torch.cat(qlab)   # (N,K,d), (N*Q,d), (N*Q,)


# ----------------------------- fast-adaptation methods ----------------------------- #
def adapt_prototype(sup, qry):
    proto = sup.mean(1)                       # (N, d)  -- episodic memory write
    dist = torch.cdist(qry, proto)
    return (-dist).argmax(1)


def adapt_fastweights(sup, qry):
    # Hebbian associative memory:  A = sum_i v_i k_i^T ,  read = A q   [sec 5]
    N, K, d = sup.shape
    keys = F.normalize(sup.reshape(N * K, d), dim=1)             # k_i
    vals = F.one_hot(torch.arange(N, device=sup.device).repeat_interleave(K)).float()  # v_i
    A = vals.t() @ keys                                          # (N, d)  fast weights
    q = F.normalize(qry, dim=1)
    return (q @ A.t()).argmax(1)                                 # read A q


def adapt_finetune(sup, qry, steps, lr, device):
    # the "rewrite weights for every new task" approach: SGD a fresh head on support
    N, K, d = sup.shape
    head = nn.Linear(d, N).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    X = sup.reshape(N * K, d).detach()
    y = torch.arange(N, device=device).repeat_interleave(K)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(head(X), y).backward()
        opt.step()
    with torch.no_grad():
        return head(qry).argmax(1)


def benchmark_fewshot(emb, emb_rand, device, n_way, k_shot, q_query, episodes, ft_steps, ft_lr):
    gen = torch.Generator().manual_seed(123)
    methods = ["prototype", "fastweights", f"finetune({ft_steps})", "proto(random-enc)"]
    acc = {m: 0.0 for m in methods}
    adapt_t = {m: 0.0 for m in methods}
    n = 0
    for _ in range(episodes):
        sup, qry, qlab = sample_emb_episode(emb, n_way, k_shot, q_query, gen)
        qlab = qlab.to(device)
        # prototype
        t = time.time(); p = adapt_prototype(sup, qry)
        if device.type == "mps": torch.mps.synchronize()
        adapt_t["prototype"] += time.time() - t; acc["prototype"] += (p == qlab).float().mean().item()
        # fast weights
        t = time.time(); p = adapt_fastweights(sup, qry)
        if device.type == "mps": torch.mps.synchronize()
        adapt_t["fastweights"] += time.time() - t; acc["fastweights"] += (p == qlab).float().mean().item()
        # finetune
        t = time.time(); p = adapt_finetune(sup, qry, ft_steps, ft_lr, device)
        if device.type == "mps": torch.mps.synchronize()
        adapt_t[f"finetune({ft_steps})"] += time.time() - t
        acc[f"finetune({ft_steps})"] += (p == qlab).float().mean().item()
        # random-encoder prototype (ablation)
        sr, qr, _ = sample_emb_episode(emb_rand, n_way, k_shot, q_query, gen)  # note: re-sample on rand emb
        n += 1

    # random-encoder ablation done on matched episodes separately for clean numbers
    gen2 = torch.Generator().manual_seed(123)
    for _ in range(episodes):
        sup, qry, qlab = sample_emb_episode(emb_rand, n_way, k_shot, q_query, gen2)
        qlab = qlab.to(device)
        p = adapt_prototype(sup, qry)
        acc["proto(random-enc)"] += (p == qlab).float().mean().item()

    print(f"\n================ FEW-SHOT  ({n_way}-way {k_shot}-shot, {episodes} episodes) ================")
    print(f"{'method':20s} {'accuracy':>9s} {'adapt ms/ep':>13s}")
    for m in methods:
        ms = 1000 * adapt_t[m] / episodes if adapt_t[m] else 0.0
        print(f"{m:20s} {acc[m]/episodes:9.3f} {ms:13.2f}")


# ----------------------------- continual learning / forgetting ----------------------------- #
def continual_test(emb, device, n_tasks, classes_per_task, k_shot, q_query, ft_steps, ft_lr):
    """Tasks arrive sequentially. After each, measure accuracy on ALL tasks seen so far.
       memory: accumulate prototypes.   finetune: one shared head, SGD on NEW task only."""
    gen = torch.Generator().manual_seed(7)
    order = torch.randperm(len(emb), generator=gen)[: n_tasks * classes_per_task]
    tasks = [order[i * classes_per_task:(i + 1) * classes_per_task].tolist() for i in range(n_tasks)]

    d = emb[0].size(1)
    total_classes = n_tasks * classes_per_task

    # fixed support/query split per class
    sup_emb, qry_emb = {}, {}
    for gi, c in enumerate(order.tolist()):
        e = emb[c]
        idx = torch.randperm(e.size(0), generator=gen)[:k_shot + q_query]
        sup_emb[gi] = e[idx[:k_shot]]
        qry_emb[gi] = e[idx[k_shot:k_shot + q_query]]

    proto_mem = torch.zeros(total_classes, d, device=device)   # hippocampal memory
    head = nn.Linear(d, total_classes).to(device)              # shared slow head
    opt = torch.optim.Adam(head.parameters(), lr=ft_lr)

    def eval_upto(t):
        gids = list(range(0, (t + 1) * classes_per_task))
        Xq = torch.cat([qry_emb[g] for g in gids])
        yq = torch.cat([torch.full((qry_emb[g].size(0),), g) for g in gids]).to(device)
        # memory: nearest prototype among learned classes
        learned = proto_mem[gids]
        mem_pred = torch.tensor(gids, device=device)[(-torch.cdist(Xq, learned)).argmax(1)]
        mem_acc = (mem_pred == yq).float().mean().item()
        with torch.no_grad():
            mask = torch.full((total_classes,), float("-inf"), device=device); mask[gids] = 0
            ft_pred = (head(Xq) + mask).argmax(1)
        ft_acc = (ft_pred == yq).float().mean().item()
        return mem_acc, ft_acc

    print(f"\n================ CONTINUAL LEARNING ({n_tasks} tasks x {classes_per_task} new classes, {k_shot}-shot) ================")
    print(f"{'after task':>10s} {'MEM all':>9s} {'MEM task0':>10s} {'FT all':>8s} {'FT task0':>9s}")
    mem_first, ft_first = [], []
    for t in range(n_tasks):
        gids = list(range(t * classes_per_task, (t + 1) * classes_per_task))
        # FAST write to memory (one pass, no gradient)
        for g in gids:
            proto_mem[g] = sup_emb[g].mean(0)
        # SLOW finetune of shared head on NEW task only (no old data -> forgetting)
        X = torch.cat([sup_emb[g] for g in gids]).detach()
        y = torch.cat([torch.full((sup_emb[g].size(0),), g) for g in gids]).to(device)
        for _ in range(ft_steps):
            opt.zero_grad(); F.cross_entropy(head(X), y).backward(); opt.step()
        mem_all, ft_all = eval_upto(t)
        # accuracy specifically on task 0 (the oldest) to expose forgetting
        g0 = list(range(0, classes_per_task))
        Xq0 = torch.cat([qry_emb[g] for g in g0]); yq0 = torch.cat([torch.full((qry_emb[g].size(0),), g) for g in g0]).to(device)
        learned = proto_mem[list(range(0, (t+1)*classes_per_task))]
        lg = torch.tensor(list(range(0,(t+1)*classes_per_task)), device=device)
        mem0 = (lg[(-torch.cdist(Xq0, learned)).argmax(1)] == yq0).float().mean().item()
        with torch.no_grad():
            mask = torch.full((total_classes,), float("-inf"), device=device); mask[:(t+1)*classes_per_task] = 0
            ft0 = ((head(Xq0)+mask).argmax(1) == yq0).float().mean().item()
        print(f"{t:10d} {mem_all:9.3f} {mem0:10.3f} {ft_all:8.3f} {ft0:9.3f}")
        mem_first.append(mem0); ft_first.append(ft0)
    print(f"\n  task-0 accuracy after all {n_tasks} tasks:  MEMORY {mem_first[-1]:.3f}   "
          f"FINE-TUNE {ft_first[-1]:.3f}   (forgetting = {mem_first[0]-ft_first[-1]:+.3f} for FT)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--eval_episodes", type=int, default=400)
    ap.add_argument("--n_way", type=int, default=5)
    ap.add_argument("--k_shot", type=int, default=1)
    ap.add_argument("--q_query", type=int, default=5)
    ap.add_argument("--ft_steps", type=int, default=100)
    ap.add_argument("--ft_lr", type=float, default=1e-2)
    ap.add_argument("--n_tasks", type=int, default=10)
    ap.add_argument("--classes_per_task", type=int, default=5)
    args = ap.parse_args()

    device = get_device()
    print(f"device = {device}")
    print("loading Omniglot by class ...")
    bg = load_by_class(True, device)
    ev = load_by_class(False, device)
    print(f"background classes {len(bg)}  eval(held-out) classes {len(ev)}")

    torch.manual_seed(0)
    enc = ConvEncoder().to(device)
    enc_rand = ConvEncoder().to(device); enc_rand.eval()    # untrained, for ablation

    pretrain(enc, bg, device, args.episodes, lr=1e-3)

    emb = embed_all(enc, ev, device)
    emb_rand = embed_all(enc_rand, ev, device)

    benchmark_fewshot(emb, emb_rand, device, args.n_way, args.k_shot, args.q_query,
                      args.eval_episodes, args.ft_steps, args.ft_lr)
    continual_test(emb, device, args.n_tasks, args.classes_per_task, args.k_shot,
                   args.q_query, args.ft_steps, args.ft_lr)


if __name__ == "__main__":
    main()
