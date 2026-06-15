"""
Tool-calling adaptation on Qwen2.5-0.5B with ZERO fine-tuning.

We invent a custom ops tool API ("nimbus.*") with specific tool names + argument
conventions the base model has never seen. We teach it ONLY via SGFW memory
(forward passes + sparse fast-weight writes -- no gradients), then:
  1. measure bits/token on HELD-OUT tool calls (base vs +memory)
  2. SHOW actual generations: given a new request, what tool call each produces.
"""
import os, sys, time, math, random
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from qwen_sgfw import FlyMemory, forward, windows, bpc_tokens, get_device

# ---- custom tool API the base model has never seen ----
SERVICES = ["checkout", "payments", "search", "inventory", "auth", "billing",
            "recommend", "shipping", "catalog", "notify"]
TEMPLATES = [
 ("Show me the {m} for the {s} service over the last {w}.",
  'nimbus.query_metrics(service="{s}", metric="{m}", window="{w}")',
  lambda r: dict(m=r.choice(["latency_p99", "error_rate", "qps", "cpu_usage", "latency_p50"]),
                 s=r.choice(SERVICES), w=r.choice(["1h", "24h", "15m", "7d"]))),
 ("Scale the {s} worker to {n} replicas.",
  'nimbus.scale_service(name="{s}-worker", replicas={n})',
  lambda r: dict(s=r.choice(SERVICES), n=r.randint(2, 16))),
 ("Pull the {lv} logs for {s} since {w} ago.",
  'nimbus.fetch_logs(service="{s}", level="{lv}", since="{w}")',
  lambda r: dict(s=r.choice(SERVICES), lv=r.choice(["error", "warn", "info", "debug"]),
                 w=r.choice(["10m", "1h", "30m", "2h"]))),
 ("Restart the pod {p} in the {ns} namespace.",
  'nimbus.restart_pod(pod="{p}", namespace="{ns}")',
  lambda r: dict(p=r.choice(SERVICES) + "-" + r.choice(["7f9", "abc", "x21", "0d4"]),
                 ns=r.choice(["prod", "staging", "dev"]))),
 ("Create an alert when {s} {m} goes above {t}.",
  'nimbus.create_alert(service="{s}", metric="{m}", threshold={t})',
  lambda r: dict(s=r.choice(SERVICES), m=r.choice(["error_rate", "latency_p99", "cpu_usage"]),
                 t=r.choice([0.05, 200, 0.9, 500, 0.01]))),
 ("Roll back the {s} deploy to version {v}.",
  'nimbus.rollback_deploy(service="{s}", version="{v}")',
  lambda r: dict(s=r.choice(SERVICES), v=f"v{r.randint(1,9)}.{r.randint(0,9)}.{r.randint(0,9)}")),
 ("Silence alert {a} for {w}.",
  'nimbus.silence_alert(alert_id="{a}", duration="{w}")',
  lambda r: dict(a=f"ALRT-{r.randint(1000,9999)}", w=r.choice(["1h", "4h", "12h", "1d"]))),
 ("List the {sv} incidents that are still {st}.",
  'nimbus.list_incidents(severity="{sv}", status="{st}")',
  lambda r: dict(sv=r.choice(["critical", "high", "low"]), st=r.choice(["open", "ack", "investigating"]))),
]


def make_example(rng):
    req_t, call_t, gen = rng.choice(TEMPLATES)
    a = gen(rng)
    return f"# Request: {req_t.format(**a)}\n{call_t.format(**a)}\n"


@torch.no_grad()
def generate(model, ids, device, mem=None, max_new=40):
    seq = list(ids)
    for _ in range(max_new):
        h, logits = forward(model, seq, device)
        lg = mem.read(h[-1:], logits[-1:]) if mem else logits[-1:]
        seq.append(int(lg.argmax(-1)))
    return seq[len(ids):]


def main():
    device = get_device(); print(f"device = {device}")
    name = "Qwen/Qwen2.5-0.5B"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(device).eval()
    print(f"loaded {name}\n")

    rng = random.Random(0)
    examples = [make_example(rng) for _ in range(50)]
    store_text = "".join(examples[:38])      # learn from 38
    eval_examples = examples[38:]             # 12 held out
    eval_text = "".join(eval_examples)
    gen_text = "The quarterly report showed steady growth across the major regions."

    store_ids = tok(store_text).input_ids
    eval_ids = tok(eval_text).input_ids
    gen_ids = tok(gen_text).input_ids
    print(f"store {len(store_ids)} tokens (38 calls) | held-out {len(eval_ids)} (12 calls)")

    ar_base = bpc_tokens(model, eval_ids, device)
    gen_base = bpc_tokens(model, gen_ids, device)

    # build memory (zero fine-tuning)
    mem = FlyMemory(model, device, m=2048, k=32, eta=4.0, theta=1.5, gate_lo=0.25)
    obs = set()
    for win in windows(store_ids):
        obs.update(win[1:])
    mem.set_vocab(obs)
    t0 = time.time(); wrote = total = 0
    for _ in range(4):
        for win in windows(store_ids):
            if len(win) < 2: continue
            h, lg = forward(model, win, device)
            w, t = mem.write(h[:-1], lg[:-1], torch.tensor(win[1:], device=device))
            wrote += w; total += t
    build_t = time.time() - t0

    ar_mem = bpc_tokens(model, eval_ids, device, mem=mem)
    gen_mem = bpc_tokens(model, gen_ids, device, mem=mem)

    print(f"\nmemory built {build_t:.1f}s, NO fine-tuning | matrix {tuple(mem.W.shape)} | "
          f"traces {mem.Kbuf.shape[0]} | writes {100*wrote/total:.0f}% surprising")
    print("\n========= bits/token (lower = better) =========")
    print(f"  held-out tool calls : base {ar_base:.3f} -> memory {ar_mem:.3f}  "
          f"({100*(ar_base-ar_mem)/ar_base:+.0f}%)")
    print(f"  general English     : base {gen_base:.3f} -> memory {gen_mem:.3f}  "
          f"(drift {gen_mem-gen_base:+.3f})")

    # ---- actual generations on NEW requests ----
    print("\n========= GENERATION: base model vs +memory (zero fine-tuning) =========")
    # prime the call start ('nimbus.') and let each complete the tool call;
    # the tools are INVENTED, so base can only hallucinate the API surface.
    probes = [
        "# Request: Show me the error_rate for the auth service over the last 24h.\nnimbus.",
        "# Request: Scale the search worker to 12 replicas.\nnimbus.",
        "# Request: Roll back the billing deploy to version v3.1.0.\nnimbus.",
        "# Request: Pull the error logs for payments since 1h ago.\nnimbus.",
    ]
    for pr in probes:
        pid = tok(pr).input_ids
        b = tok.decode(generate(model, pid, device, mem=None)).split("\n")[0]
        m = tok.decode(generate(model, pid, device, mem=mem)).split("\n")[0]
        print(f"\n{pr.strip().split(chr(10))[0]}")
        print(f"  base   : nimbus.{b.strip()[:80]}")
        print(f"  +memory: nimbus.{m.strip()[:80]}")


if __name__ == "__main__":
    main()
