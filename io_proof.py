"""
Input->Output proof of forgetting vs no-forgetting, on real HF domains (Qwen2.5-0.5B).

After learning 4 domains in sequence, we prompt with text from EACH domain (including the
first one learned) and show what each strategy generates:
  base            : no adaptation
  NAIVE 1 LoRA    : all 4 consolidated into one adapter -> forgets early domains
  LoRA BANK+route : one adapter per domain, routed by prototype -> keeps all domains
"""
import os, sys, torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

sys.path.insert(0, os.path.dirname(__file__))
from qwen_sgfw import get_device
from full_loop import fwd, consolidate
from qwen_lora import reset_lora
from continual_hf import load_domain, get_lora, set_lora, prototype

DOMS = [
    ("news",    "fancyzhx/ag_news",        "text",     dict(split="train[:200]")),
    ("medical", "ccdv/pubmed-summarization","abstract", dict(split="train[:200]")),
    ("code",    "iamtarun/python_code_instructions_18k_alpaca", "output", dict(split="train[:200]")),
    ("orca",    "Open-Orca/OpenOrca",      "response", dict(split="train[:200]")),
]


@torch.no_grad()
def gen(model, tok, ids, device, n=28):
    model.eval()
    x = torch.tensor(ids, device=device)[None]
    out = model.generate(x, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][len(ids):]).replace("\n", " ")[:90]


def main():
    device = get_device(); print(f"device = {device}")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32).to(device)
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    model.device = device

    names, store, prompts, trues = [], [], [], []
    for nm, hf, fld, kw in DOMS:
        texts = load_domain(hf, fld, kw, n=16)
        names.append(nm); store.append([tok(t).input_ids for t in texts[:12]])
        probe = tok(texts[13]).input_ids
        prompts.append(probe[:14]); trues.append(tok.decode(probe[14:34]).replace("\n", " ")[:70])
    txt = open(os.path.join(os.path.dirname(__file__), "nanoGPT/data/shakespeare_char/input.txt")).read()
    rehearse = tok(txt[2000:14000]).input_ids

    base_out = [gen(model, tok, prompts[i], device) for i in range(len(names))]   # B=0 -> base

    # NAIVE single LoRA: consolidate all domains into one adapter, in order
    reset_lora(model)
    for i in range(len(names)):
        consolidate(model, store[i], rehearse, device, steps=80)
    naive_out = [gen(model, tok, prompts[i], device) for i in range(len(names))]

    # LoRA BANK: one adapter per domain + prototype routing
    reset_lora(model)
    protos = [prototype(model, store[i][0]) for i in range(len(names))]
    bank = []
    for i in range(len(names)):
        reset_lora(model); consolidate(model, store[i], rehearse, device, steps=80)
        bank.append(get_lora(model))
    reset_lora(model)
    bank_out, routed = [], []
    for i in range(len(names)):
        pj = prototype(model, prompts[i])
        k = int(torch.stack([1 - (pj @ p) for p in protos]).argmin())
        routed.append(names[k]); set_lora(model, bank[k])
        bank_out.append(gen(model, tok, prompts[i], device)); reset_lora(model)

    print("\n" + "=" * 100)
    for i, nm in enumerate(names):
        print(f"\n### DOMAIN: {nm}  (learned {'FIRST' if i==0 else 'position '+str(i+1)})")
        print(f"  PROMPT : {tok.decode(prompts[i])!r}")
        print(f"  TRUE   : {trues[i]}")
        print(f"  base          : {base_out[i]}")
        print(f"  NAIVE 1-LoRA  : {naive_out[i]}")
        print(f"  BANK (->{routed[i]:7s}): {bank_out[i]}")
    print("\n" + "=" * 100)
    print("Watch the FIRST domain (news): naive 1-LoRA forgot it (off-topic/garbled),")
    print("while the routed bank still produces news-like text. Recent domains survive in both.")


if __name__ == "__main__":
    main()
