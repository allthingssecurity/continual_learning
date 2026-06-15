"""
The practical recommendation: consolidate a streaming domain into ONE LoRA via
INTERLEAVED REPLAY, on Qwen2.5-0.5B.

This is the SLOW path (cortex). We compare:
  base                    : frozen model
  LoRA, no replay         : fine-tune one LoRA on tool calls only  (catastrophic forgetting)
  LoRA, interleaved replay: same LoRA, but each batch mixes tool calls + rehearsed general
                            English  (learn the new domain, keep the old)

Payoffs to show:
  1. GENERATION now works  -- LoRA learns request->tool mapping (memory alone couldn't)
  2. NO forgetting         -- replay keeps general English; no-replay destroys it
One adapter absorbs the domain; you don't spawn a LoRA per batch.
"""
import os, sys, time, math, random
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

sys.path.insert(0, os.path.dirname(__file__))
from qwen_sgfw import windows, get_device
from qwen_tools import make_example

# general-English rehearsal corpus (stands in for "replay of old knowledge")
GENERAL = (
 "The committee met on Tuesday to review the annual budget and the proposed changes. "
 "She walked along the quiet shore at dawn, watching the gulls circle over the water. "
 "Economists warned that rising interest rates could slow investment in the coming year. "
 "The novel follows two brothers who inherit a failing farm in the north of the country. "
 "After a long debate, the council agreed to fund the new library and repair the bridge. "
 "He explained that the engine loses efficiency when the valves are not properly cleaned. "
 "The children built a small raft from driftwood and floated it across the shallow pond. "
 "Researchers found that sleep plays a central role in how the brain stores new memories. "
 "The chef simmered the sauce for hours until it thickened and the flavors deepened. "
 "Travelers crossed the high mountain pass before the first heavy snow of the season. "
) * 3

# held-out general text the rehearsal NEVER sees (for an honest forgetting measure)
GENERAL_EVAL = (
 "The orchestra tuned their instruments as the audience slowly filled the old concert hall. "
 "Farmers in the valley worried that the late frost would damage the young vines this spring. "
 "The professor argued that the treaty had reshaped the borders of three neighboring states. "
 "A faint smell of rain drifted through the window as she finished the last page of her letter."
)


@torch.no_grad()
def sample_replay(model, tok, device, length=96):
    """Generative replay: the model rehearses its OWN samples (self-representative,
       unlike a hand-written corpus). This is the hippocampal-replay analogue."""
    model.eval()
    seeds = ["The", "In recent years", "She said that", "It was", "According to the report",
             "Once upon a time", "The history of", "Many people believe", "After the war",
             "Scientists have found"]
    texts = []
    for s in seeds:
        ids = tok(s, return_tensors="pt").input_ids.to(device)
        out = model.generate(ids, max_new_tokens=length, do_sample=True, top_p=0.95,
                             temperature=0.9, pad_token_id=tok.eos_token_id)
        texts.append(tok.decode(out[0], skip_special_tokens=True))
    return tok("\n".join(texts)).input_ids


def reset_lora(model):
    for m in model.modules():
        if hasattr(m, "lora_A"):
            for k in m.lora_A:
                nn.init.kaiming_uniform_(m.lora_A[k].weight, a=math.sqrt(5))
            for k in m.lora_B:
                nn.init.zeros_(m.lora_B[k].weight)


@torch.no_grad()
def bpc(model, ids, device, w=256):
    model.eval()
    nll, n = 0.0, 0
    for win in windows(ids, w):
        if len(win) < 2: continue
        x = torch.tensor(win, device=device)[None]
        logits = model(x).logits[0][:-1]
        y = torch.tensor(win[1:], device=device)
        p = F.softmax(logits, dim=-1)
        nll += -torch.log(p.gather(1, y[:, None]).clamp_min(1e-9)).sum().item(); n += y.numel()
    return (nll / n) / math.log(2)


def train_lora(model, tool_ids, gen_ids, device, steps, replay, lr=2e-4, block=128, bs=4):
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng = random.Random(0)

    def sample(ids, n):
        return [ids[i:i + block + 1] for i in
                (rng.randint(0, len(ids) - block - 1) for _ in range(n))]

    for _ in range(steps):
        batch = (sample(tool_ids, bs // 2) + sample(gen_ids, bs - bs // 2)) if replay \
            else sample(tool_ids, bs)
        x = torch.tensor(batch, device=device)
        opt.zero_grad()
        logits = model(x[:, :-1]).logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()


@torch.no_grad()
def gen(model, tok, prompt, device, n=40):
    model.eval()
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    out = model.generate(ids, max_new_tokens=n, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids.shape[1]:]).split("\n")[0]


def main():
    device = get_device(); print(f"device = {device}")
    name = "Qwen/Qwen2.5-0.5B"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(device)

    rng = random.Random(0)
    examples = [make_example(rng) for _ in range(60)]
    tool_ids = tok("".join(examples[:48])).input_ids
    eval_tool = tok("".join(examples[48:])).input_ids
    # "old knowledge" = real English (Shakespeare text). DISJOINT replay vs eval splits.
    txt = open(os.path.join(os.path.dirname(__file__),
               "nanoGPT/data/shakespeare_char/input.txt")).read()
    gen_ids = tok(txt[2000:14000]).input_ids          # replay corpus (rehearsed)
    eval_gen = tok(txt[40000:46000]).input_ids        # held-out, disjoint, same distribution

    lora = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      lora_dropout=0.0, task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    print(f"tool store {len(tool_ids)} tok | held-out {len(eval_tool)} | "
          f"replay {len(gen_ids)} | gen-eval {len(eval_gen)} (disjoint)")
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"LoRA r=16 -> {n_train:,} trainable params ({100*n_train/sum(p.numel() for p in model.parameters()):.2f}% of model)\n")

    probes = [
        "# Request: Show me the qps for the catalog service over the last 6h.\n",
        "# Request: Restart the pod auth-7f9 in the prod namespace.\n",
        "# Request: Silence alert ALRT-4242 for 4h.\n",
    ]

    gp = ["The committee met on Tuesday to review the",
          "She walked along the quiet shore at dawn and"]

    rows = []
    # base = LoRA at init (B=0 -> identity)
    rows.append(("base (no LoRA)", bpc(model, eval_tool, device), bpc(model, eval_gen, device)))
    base_gens = [gen(model, tok, p, device) for p in probes]
    base_ggen = [gen(model, tok, p, device, n=24) for p in gp]

    # ONE LoRA, interleaved replay
    reset_lora(model)
    t = time.time(); train_lora(model, tool_ids, gen_ids, device, steps=150, replay=True, lr=1e-4)
    rep_t = time.time() - t
    rows.append(("LoRA + replay", bpc(model, eval_tool, device), bpc(model, eval_gen, device)))
    replay_gens = [gen(model, tok, p, device) for p in probes]
    replay_ggen = [gen(model, tok, p, device, n=24) for p in gp]

    # same LoRA, NO replay (tool calls only)
    reset_lora(model)
    train_lora(model, tool_ids, gen_ids, device, steps=150, replay=False, lr=1e-4)
    rows.append(("LoRA no-replay", bpc(model, eval_tool, device), bpc(model, eval_gen, device)))
    noreplay_gens = [gen(model, tok, p, device) for p in probes]
    noreplay_ggen = [gen(model, tok, p, device, n=24) for p in gp]

    sh0 = rows[0][2]
    print(f"(consolidation: 150 steps, {rep_t:.0f}s)\n")
    print("================ bits/token (lower=better) ================")
    print(f"{'method':22s} {'tool calls':>11s} {'general Eng':>12s} {'forgetting':>11s}")
    for nm, t_, g_ in rows:
        print(f"{nm:22s} {t_:11.3f} {g_:12.3f} {g_-sh0:+11.3f}")

    print("\n================ GENERATION on NOVEL tool requests (the NEW skill) ================")
    for i, p in enumerate(probes):
        print(f"\n{p.strip()}")
        print(f"  base          : {base_gens[i].strip()[:78]}")
        print(f"  LoRA+replay   : {replay_gens[i].strip()[:78]}")
        print(f"  LoRA no-replay: {noreplay_gens[i].strip()[:78]}")

    print("\n================ GENERATION on plain ENGLISH (the OLD skill) ================")
    print("   (same prompt to all; this is where replay vs no-replay differ)")
    for i, p in enumerate(gp):
        print(f"\n{p} ...")
        print(f"  base          : {base_ggen[i].strip()[:78]}")
        print(f"  LoRA+replay   : {replay_ggen[i].strip()[:78]}")
        print(f"  LoRA no-replay: {noreplay_ggen[i].strip()[:78]}")


if __name__ == "__main__":
    main()
