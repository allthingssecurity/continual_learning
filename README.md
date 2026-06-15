# Cortico-Hippocampal Continual Learning

Brain-inspired continual learning for neural nets and LLMs — **learn new domains fast,
without forgetting old ones, without retraining the base model.**

The system separates learning into two timescales, like the brain:

- **Fast memory (hippocampus)** — a sparse associative / kNN store. New knowledge is written
  in one shot (no gradients), usable immediately, and gated so it never disturbs old knowledge.
- **Slow weights (cortex)** — one or more LoRA adapters. Stable patterns are *consolidated*
  from memory into weights via interleaved replay; adapters are routed at inference and a new
  one is spawned only when capacity saturates.

Everything here is runnable on a single machine (Apple-Silicon `mps`, CUDA, or CPU) and every
claim is backed by a script you can reproduce.

---

## TL;DR results (all measured by the scripts in this repo)

| Experiment | Result | Script |
|---|---|---|
| Local predictive-Hebbian learning on MNIST (no backprop) | 95.4% vs 97.9% backprop | `lphl_mnist.py` |
| Predictive-coding GPT on Shakespeare (no cross-layer backprop) | trains, ~0.5 nats off backprop | `gpt_lphl.py` |
| Few-shot + no-forgetting on Omniglot | 97.5% 1-shot; **0% forgetting** vs fine-tune's collapse | `hfcl_omniglot.py` |
| Sparse (FlyHash) key vs dense for the memory matrix | **flat recall to 150 facts** vs dense degrading | `capacity.py` |
| Teach Qwen2.5-0.5B a niche format (cXML), no fine-tuning | **−16% bits/token**, general English **+0.00** | `qwen_sgfw.py` |
| Continual stream, **6 real HF domains** | fast memory **+0.01** forgetting vs naive LoRA **+2.28** | `continual_hf.py` |
| Consolidate to ONE LoRA via interleaved replay | tool-call **generation works**; **5.7× less** forgetting than naive FT | `qwen_lora.py` |
| Full hippocampus→cortex loop (fast use → consolidate → evict) | bounded memory, both domains retained | `full_loop.py` |
| Input/output proof of forgetting vs no-forgetting | naive LoRA garbles the first domain; routed bank keeps it | `io_proof.py` |

---

## Install

```bash
python3.11 -m venv .venv && source .venv/bin/activate     # or: uv venv --python 3.11 .venv
pip install -r requirements.txt

# nanoGPT (used by the char-level / predictive-coding experiments) + its data
git clone --depth 1 https://github.com/karpathy/nanoGPT.git
python nanoGPT/data/shakespeare_char/prepare.py
```

The Qwen experiments download `Qwen/Qwen2.5-0.5B` (~1 GB) and the HF datasets on first run.

Device is auto-detected (`mps` → `cuda` → `cpu`).

---

## Run the tests (fast, no downloads)

```bash
pytest -q            # or: python tests/test_core.py
```

These test the algorithm substrate directly (FlyHash sparsity & capacity, the one-shot delta
write, kNN retrieval + gate, the surprise gate) on synthetic tensors in a few seconds.

---

## The library: `core.py`

The reusable, model-independent mechanisms:

```python
from core import make_projection, flyhash, AssocMemory, KNNStore, surprise_gate
```

- `flyhash(h, R, k)` — sparse high-dim "sketch" key (decorrelates → high capacity).
- `AssocMemory` — fast-weight matrix with the **one-shot delta write** `dW = η(onehot−p)·kᵀ` (no backprop).
- `KNNStore` — episodic memory with a **distance gate** (fires only for in-domain queries).
- `surprise_gate` — event-triggered plasticity (only write what's surprising).

The LLM experiments use these exact ideas wired onto a real model.

---

## Experiments (each is a standalone script)

### 1. Local learning without backprop (the starting point)
```bash
python lphl_mnist.py          # predictive-Hebbian MLP on MNIST vs backprop
python gpt_lphl.py            # predictive-coding nanoGPT vs backprop on Shakespeare
```
Finding: local learning *works* but doesn't beat optimized backprop — so the goal shifts from
"replace backprop" to "learn fast without forgetting."

### 2. Fast/slow memory (the reset)
```bash
python hfcl_omniglot.py       # frozen encoder + episodic memory: 1-shot, zero forgetting
python hfcl_gpt.py            # kNN-LM memory on nanoGPT: recall vs generalization + consolidation
```

### 3. The capacity of the memory substrate
```bash
python capacity.py            # dense vs FlyHash-sparse key; control isolates SPARSITY as the win
```

### 4. The plasticity controller (not just LoRA/RAG)
```bash
python sgfw.py                # surprise-gated fast-weights: one-shot write, homeostasis, conflict detect
python continual.py           # 6 domains streamed (char model): memory vs fine-tune forgetting matrices
```

### 5. Real LLM (Qwen2.5-0.5B), zero fine-tuning
```bash
python qwen_sgfw.py           # adapt to SAP-Ariba cXML via memory; general English untouched
python qwen_knn.py            # kNN memory; shows recall improves, novel-request generation needs cortex
python qwen_tools.py          # custom tool-calling API; memory helps scoring, not generation
```

### 6. The cortex: consolidation into LoRA
```bash
python qwen_lora.py           # ONE LoRA + interleaved replay: generation works, no forgetting
```

### 7. The full loop and the real-domain proof
```bash
python full_loop.py           # hippocampus → consolidate → evict, end to end
python continual_hf.py        # 6 REAL HF domains: memory vs naive LoRA vs routed LoRA bank
python io_proof.py            # input→output: naive LoRA forgets domain #1; routed bank keeps it
```

---

## Inference flow (how a request is served)

```
request → BASE MODEL (always) → hidden state h
              ├── ROUTER(h): nearest domain prototype → switch on that LoRA (or none)
              └── FAST MEMORY(h): close to a stored trace? → blend kNN vote (gated by distance)
          → combine → next token
```

Both extra layers are **gated by relevance**: an unrelated query gets pure base (no interference).

## When a new domain arrives

1. **Instantly**: write its episodes to fast memory (no training) → usable now.
2. **During "sleep"**: replay those traces into a LoRA, **interleaved with rehearsal** (prevents
   forgetting). Reuse an adapter if it fits; **spawn a new one if capacity saturates**.
3. **Evict** the consolidated traces → memory stays bounded.

See `docs/ARCHITECTURE.md` for the detailed design and the honest limitations.

---

## Honest limitations (measured, not hidden)

- Fast memory gives **zero-forgetting recall** but the store **grows** — consolidation + eviction bound it.
- A single LoRA has **finite capacity**; cramming many domains causes interference (forgetting) →
  that's the signal to spawn another adapter.
- Memory teaches a domain's **form** (big perplexity wins) but **request→output reasoning** needs
  consolidation into weights (`qwen_knn.py` vs `qwen_lora.py` shows exactly this boundary).
- Prototype **routing is imperfect** for overlapping domains (e.g. wiki/orca/reviews) — similar
  domains should share an adapter rather than each getting one.
- Numbers come from **small models and small data subsets**; the *deltas* (forgetting, recall) are
  the signal, not the absolute perplexities.

## License

MIT. nanoGPT (cloned separately) is MIT © Andrej Karpathy.
