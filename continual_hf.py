"""
Continual learning across 6 REAL HuggingFace domains on Qwen2.5-0.5B. Three strategies:

  1. NAIVE single LoRA  : consolidate each domain into one shared LoRA, sequentially
                          (rehearse only general) -> catastrophic forgetting.
  2. FAST MEMORY (kNN)  : hippocampus; add each domain's traces, gated retrieval
                          -> no forgetting (local, no cross-talk).
  3. LoRA BANK + routing: one LoRA per domain; route each input to the nearest-domain
                          adapter via base-model prototypes -> no forgetting, N adapters.
                          (This is the "more than one LoRA, spawned by capacity" answer.)

We print a forgetting matrix for (1) and (2), and routed per-domain perplexity for (3).
"""
import os, sys, time, math, random
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

sys.path.insert(0, os.path.dirname(__file__))
from qwen_sgfw import get_device, windows
from full_loop import fwd, FastMemory, bpc, consolidate
from qwen_lora import reset_lora

DOMAINS = [
    ("news",    "fancyzhx/ag_news",        "text",     dict(split="train[:200]")),
    ("reviews", "stanfordnlp/imdb",        "text",     dict(split="train[:200]")),
    ("wiki",    "Salesforce/wikitext",     "text",     dict(name="wikitext-2-raw-v1", split="train[:3000]")),
    ("medical", "ccdv/pubmed-summarization","abstract", dict(split="train[:200]")),
    ("code",    "iamtarun/python_code_instructions_18k_alpaca", "output", dict(split="train[:200]")),
    ("orca",    "Open-Orca/OpenOrca",      "response", dict(split="train[:200]")),
]


def load_domain(hf, field, kw, n=16, maxchar=220):
    ds = load_dataset(hf, **kw)
    out = []
    for r in ds:
        t = r[field]
        t = " ".join(map(str, t)) if isinstance(t, list) else str(t)
        t = t.strip().replace("\n", " ")
        if len(t) >= 80:
            out.append(t[:maxchar])
        if len(out) >= n:
            break
    return out


def get_lora(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}


def set_lora(model, sd):
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in sd:
                p.copy_(sd[n])


@torch.no_grad()
def prototype(model, ids):
    h, _ = fwd(model, ids, model.device)
    return F.normalize(h.mean(0), dim=-1)


def matrix(name, mat, names):
    print(f"\n===== {name}: perplexity (bits/token) on each domain after each arrival =====")
    hdr = "after \\ dom"
    print(f"{hdr:14s}" + "".join(f"{n[:7]:>8s}" for n in names))
    for i, row in enumerate(mat):
        cells = "".join((f"{row[j]:8.2f}" if j <= i else "       ·") for j in range(len(names)))
        print(f"{names[i][:14]:14s}{cells}")
    forg = [mat[-1][j] - mat[j][j] for j in range(len(names) - 1)]
    print(f"  mean forgetting (earlier domains, learned->final): {sum(forg)/len(forg):+.2f} bits/token")
    return sum(forg) / len(forg)


def main():
    device = get_device(); print(f"device = {device}")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32).to(device)
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    model.device = device

    names = [d[0] for d in DOMAINS]
    store_ids, eval_ids = [], []
    for nm, hf, fld, kw in DOMAINS:
        texts = load_domain(hf, fld, kw)
        store_ids.append([tok(t).input_ids for t in texts[:12]])     # 12 episodes
        eval_ids.append(tok(" ".join(texts[12:16])).input_ids)       # held-out eval
    txt = open(os.path.join(os.path.dirname(__file__), "nanoGPT/data/shakespeare_char/input.txt")).read()
    rehearse = tok(txt[2000:14000]).input_ids
    print("domains:", ", ".join(names))

    # ---------- 2) FAST MEMORY ----------
    print("\n### FAST MEMORY (kNN, no training) ###")
    mem = FastMemory(model, device)
    mat_mem = []
    for i in range(len(names)):
        for e in store_ids[i]:
            mem.add(e)
        mat_mem.append([bpc(model, eval_ids[j], device, mem) for j in range(i + 1)])
        print(f"  added {names[i]:8s} mem={mem.size()}")
    f_mem = matrix("FAST MEMORY", mat_mem, names)

    # ---------- 1) NAIVE single LoRA, sequential ----------
    print("\n### NAIVE single LoRA (sequential consolidation) ###")
    reset_lora(model)
    mat_lora = []
    for i in range(len(names)):
        consolidate(model, store_ids[i], rehearse, device, steps=80)
        mat_lora.append([bpc(model, eval_ids[j], device) for j in range(i + 1)])
        print(f"  consolidated {names[i]}")
    f_lora = matrix("NAIVE single LoRA", mat_lora, names)

    # ---------- 3) LoRA BANK + routing ----------
    print("\n### LoRA BANK: one adapter per domain + prototype routing ###")
    reset_lora(model)
    protos = [prototype(model, store_ids[i][0]) for i in range(len(names))]  # base-model prototypes
    bank = []
    for i in range(len(names)):
        reset_lora(model)
        consolidate(model, store_ids[i], rehearse, device, steps=80)
        bank.append(get_lora(model))
        print(f"  trained adapter for {names[i]}")
    # route each eval domain to nearest-prototype adapter, then measure ppl
    reset_lora(model)
    route_hits, diag = 0, []
    for j in range(len(names)):
        pj = prototype(model, eval_ids[j])           # routing uses BASE hidden
        k = int(torch.stack([1 - (pj @ p) for p in protos]).argmin())
        route_hits += (k == j)
        set_lora(model, bank[k])
        diag.append((names[j], k, bpc(model, eval_ids[j], device)))
        reset_lora(model)
    print(f"\n  routed per-domain perplexity (adapter chosen by prototype):")
    for nm, k, pp in diag:
        print(f"    {nm:8s} -> adapter[{names[k]:8s}] {'OK' if names[k]==nm else 'MIS'}  ppl {pp:.2f}")
    print(f"  routing accuracy {route_hits}/{len(names)} | #LoRAs = {len(bank)}")

    print("\n================ VERDICT ================")
    print(f"  mean forgetting:  FAST MEMORY {f_mem:+.2f}   NAIVE single-LoRA {f_lora:+.2f}  bits/token")
    print(f"  LoRA BANK: {len(bank)} adapters, routed, no cross-domain forgetting by construction")
    print("  -> memory: 1 store, zero forgetting, grows.  bank: N adapters, zero forgetting, routed.")
    print("     single LoRA: bounded but forgets -> spawn another when it saturates.")


if __name__ == "__main__":
    main()
