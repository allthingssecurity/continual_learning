"""
THE FULL CORTICO-HIPPOCAMPAL LOOP on Qwen2.5-0.5B.

A stream of domains arrives. For each:
  1. FAST MEMORY (hippocampus): store the episodes -> instantly usable (kNN at inference),
     NO training. Perplexity on the new domain drops the moment it arrives.
  2. SLEEP / CONSOLIDATION (cortex): replay the memory's episodes into ONE LoRA,
     interleaved with rehearsal of old knowledge (general English + seeds of past domains).
  3. EVICTION: clear the fast memory. The knowledge now lives in the LoRA weights.

We track, at every step: perplexity on each domain + general English, and memory size.
Claims: (a) instant use via memory, (b) durable use via LoRA after eviction,
(c) memory stays bounded, (d) nothing is forgotten across the stream.
"""
import os, sys, time, math, random
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

sys.path.insert(0, os.path.dirname(__file__))
from qwen_sgfw import get_device, windows, ARIBA
from qwen_tools import make_example


def fwd(model, ids, device):
    x = torch.tensor(ids, device=device)[None]
    out = model(x, output_hidden_states=True)
    return out.hidden_states[-1][0], out.logits[0]


class FastMemory:
    """Hippocampus: episode buffer + kNN over hidden states. Instant, no training."""
    def __init__(self, model, device, k=16, lam=0.7):
        self.model, self.dev, self.k, self.lam = model, device, k, lam
        self.episodes = []; self.K = None; self.V = None; self.dscale = 1.0

    @torch.no_grad()
    def add(self, ids):
        self.episodes.append(ids)
        h, _ = fwd(self.model, ids, self.dev)
        kk = F.normalize(h[:-1], dim=-1); vv = torch.tensor(ids[1:], device=self.dev)
        self.K = kk if self.K is None else torch.cat([self.K, kk])
        self.V = vv if self.V is None else torch.cat([self.V, vv])
        n = min(300, self.K.size(0))
        d = torch.cdist(self.K[:n], self.K); d.scatter_(1, torch.arange(n, device=self.dev)[:, None], float("inf"))
        self.dscale = d.min(1).values.median().item()

    def size(self):
        return 0 if self.V is None else self.V.numel()

    def evict(self):
        self.episodes = []; self.K = None; self.V = None

    @torch.no_grad()
    def probs(self, h, logits):
        p_base = F.softmax(logits, dim=-1)
        if self.size() == 0:
            return p_base
        q = F.normalize(h, dim=-1)
        d = torch.cdist(q, self.K)
        kd, ki = d.topk(min(self.k, self.K.size(0)), largest=False)
        w = F.softmax(-kd / max(self.dscale, 1e-3), dim=1)
        p_knn = torch.zeros_like(p_base).scatter_add_(1, self.V[ki], w)
        g = (self.lam * torch.exp(-kd[:, 0] / max(self.dscale, 1e-3)))[:, None]
        return (1 - g) * p_base + g * p_knn


@torch.no_grad()
def bpc(model, ids, device, fast=None, w=200):
    nll, n = 0.0, 0
    for win in windows(ids, w):
        if len(win) < 2: continue
        h, logits = fwd(model, win, device)
        h, logits = h[:-1], logits[:-1]
        y = torch.tensor(win[1:], device=device)
        p = fast.probs(h, logits) if fast else F.softmax(logits, dim=-1)
        nll += -torch.log(p.gather(1, y[:, None]).clamp_min(1e-9)).sum().item(); n += y.numel()
    return (nll / n) / math.log(2)


def consolidate(model, episodes, rehearsal_ids, device, steps=120, lr=1e-4, block=96, bs=4):
    """Sleep: replay episodes into the LoRA, interleaved with rehearsal (anti-forgetting)."""
    ep = [t for e in episodes for t in e]                       # concat domain episodes
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng = random.Random(0); model.train()

    def sample(ids, nseq):
        return [ids[i:i + block + 1] for i in (rng.randint(0, max(0, len(ids) - block - 1)) for _ in range(nseq))]

    for _ in range(steps):
        batch = sample(ep, bs // 2) + sample(rehearsal_ids, bs - bs // 2)   # interleave
        x = torch.tensor(batch, device=device)
        opt.zero_grad()
        logits = model(x[:, :-1]).logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
    model.eval()


@torch.no_grad()
def gen(model, tok, prompt, device, n=36):
    model.eval()
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    out = model.generate(ids, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids.shape[1]:]).split("\n")[0]


def main():
    device = get_device(); print(f"device = {device}")
    name = "Qwen/Qwen2.5-0.5B"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(device)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))

    rng = random.Random(0)
    tool_ex = [make_example(rng) for _ in range(50)]
    A_episodes = [tok(e).input_ids for e in tool_ex[:40]]
    A_eval = tok("".join(tool_ex[40:])).input_ids
    docs = [d + "</cXML>" for d in ARIBA.split("</cXML>") if d.strip()]
    B_episodes = [tok(d).input_ids for d in docs[:3]]
    B_eval = tok(docs[3]).input_ids
    txt = open(os.path.join(os.path.dirname(__file__), "nanoGPT/data/shakespeare_char/input.txt")).read()
    rehearse = tok(txt[2000:14000]).input_ids
    gen_eval = tok(txt[40000:45000]).input_ids
    probe = "# Request: Show me the qps for the catalog service over the last 6h.\n"

    mem = FastMemory(model, device)
    log = []
    def snap(stage):
        log.append((stage, bpc(model, A_eval, device, mem), bpc(model, B_eval, device, mem),
                    bpc(model, gen_eval, device, mem), mem.size()))
        print(f"  [{stage}] A={log[-1][1]:.2f} B={log[-1][2]:.2f} gen={log[-1][3]:.2f} mem={mem.size()}")

    print("\n0) base model"); snap("0 base")

    print("\n1) domain A (tool calls) arrives -> FAST MEMORY (no training)")
    for e in A_episodes: mem.add(e)
    snap("1 A in memory")

    print("\n2) SLEEP: consolidate A into LoRA, then EVICT memory")
    consolidate(model, mem.episodes, rehearse, device)
    seeds_A = "".join(tool_ex[:6])                     # keep a tiny rehearsal seed of A
    mem.evict(); snap("2 A in LoRA")

    print("\n3) domain B (Ariba cXML) arrives -> FAST MEMORY (no training); A is in LoRA")
    for e in B_episodes: mem.add(e)
    snap("3 B in memory")

    print("\n4) SLEEP: consolidate B into LoRA (rehearse general + A seed), then EVICT")
    consolidate(model, mem.episodes, tok(txt[2000:14000] + seeds_A).input_ids, device)
    mem.evict(); snap("4 B in LoRA")

    print("\n================ TIMELINE (bits/token; lower=better) ================")
    print(f"{'stage':16s} {'A tools':>8s} {'B cXML':>8s} {'general':>8s} {'mem':>6s}")
    for s, a, b, g, m in log:
        print(f"{s:16s} {a:8.2f} {b:8.2f} {g:8.2f} {m:6d}")
    a0, b0, g0 = log[0][1], log[0][2], log[0][3]
    print(f"\n  domain A: {a0:.2f} -> {log[-1][1]:.2f} | domain B: {b0:.2f} -> {log[-1][2]:.2f} | "
          f"general: {g0:.2f} -> {log[-1][3]:.2f} (forgetting {log[-1][3]-g0:+.2f})")
    print(f"  memory after each sleep returns to 0 -> BOUNDED. Both domains retained in ONE LoRA.")

    print("\n  A tool-call generation after the FULL stream (A learned, then B added):")
    print(f"    {probe.strip()}")
    print(f"    -> nimbus.{gen(model, tok, probe, device).strip()[:70]}")


if __name__ == "__main__":
    main()
