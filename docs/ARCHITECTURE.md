# Architecture & Design

The Cortico-Hippocampal continual learner, in detail.

## Motivation

Standard fine-tuning rewrites weights for every new fact → **catastrophic forgetting** and
expensive retraining. The brain avoids this with two complementary systems
(Complementary Learning Systems theory):

- **Hippocampus** — fast, sparse, episodic. Learns a new item in one shot without disturbing
  cortex.
- **Neocortex** — slow, distributed. Integrates across many experiences (via replay during sleep)
  to extract durable, generalizable structure.

We mirror this with a **frozen base model + fast memory + a small bank of LoRA adapters**.

## Components

| Component | Brain analogue | Code | Property |
|---|---|---|---|
| Base model (frozen) | prior cortex | Qwen / nanoGPT | general competence; never overwritten |
| Fast memory | hippocampus | `KNNStore` / `AssocMemory` (FlyHash key) | one-shot write, instant use, gated |
| LoRA adapter(s) | consolidated cortex | `peft` LoRA | durable generalization; routed; spawnable |
| Router | retrieval/control | domain prototypes | sends a query to the right adapter |
| Consolidation | sleep / replay | interleaved replay training | memory → weights, no forgetting |
| Eviction | forgetting | clear traces post-consolidation | keeps memory bounded |

## Why a sparse (FlyHash) key

The memory matrix stores associations by superposition. Interference between two stored items is
proportional to the dot product of their keys. Dense hidden states are correlated → high
interference → low capacity. A **sparse high-dimensional code** (random projection + winner-take-all)
makes keys near-orthogonal → low interference → high capacity.

`capacity.py` proves the win is **sparsity, not dimensionality**: a dense projection to the same
2048 dims (`proj-2048`) is no better than the native 128-dim key, while the sparse `fly-2048`
keeps recall flat as facts accumulate. (Johnson–Lindenstrauss preserves dot products, so a dense
projection preserves the correlations; the winner-take-all step is what decorrelates.)

## The plasticity controller (the actual novelty)

LoRA / RAG are just storage substrates. The contribution is the **policy** around writes:

- **Surprise-gated writes** — update only on high prediction error (event-triggered, not per token).
- **One-shot local write** — `dW = η(onehot − p)·kᵀ`; no backprop into the base, no optimizer loop.
- **Homeostasis** — once learned, surprise drops below threshold → writes stop (no runaway).
- **Conflict detection** — a contradicting fact (same context, different target) is flagged, not
  silently overwritten.
- **Similarity-gated reads** — the memory/adapter only influences the output for in-domain queries.

## Inference

```
request
  └─ BASE MODEL → hidden state h, base logits
        ├─ ROUTER(h):   argmin distance to domain prototypes → activate that LoRA (or none)
        └─ FAST MEM(h): kNN over traces; gate g = exp(-d_nearest / scale)
                        logits += g · (memory vote)
        → softmax → next token
```

For an out-of-domain query: no prototype matches (base only) and the memory gate ≈ 0 → the base
model is served unchanged. This gating is why adding knowledge never degrades unrelated behavior.

## New-domain lifecycle

```
Phase 1 (instant):   write episodes to fast memory  → domain usable immediately, no training
Phase 2 (sleep):     replay traces → train a LoRA, interleaved with rehearsal of old knowledge
                       ├─ fits an existing adapter (similar, spare capacity)? → consolidate into it
                       └─ would saturate (interference ↑)?                     → spawn a new adapter
                     register the adapter's prototype with the router
Phase 3 (evict):     clear consolidated traces from fast memory → bounded
```

## How many LoRAs?

Not one per dataset. The count tracks **distinguishable durable domains**, and grows only when a
shared adapter saturates:

- similar/overlapping domains (wiki, general chat, reviews) → **share** one adapter (routing can't
  separate them anyway);
- distinct domains (code, medical, cXML) → their own adapter;
- merge stable adapters and evict dead ones to stay bounded.

`continual_hf.py` shows a single shared LoRA hitting +2.28 bits/token forgetting across 6 domains
(saturation), while the routed bank and the fast memory both keep forgetting near zero.

## Recall vs generalization (the key boundary)

- **Fast memory** = recall of *form* and *seen patterns*. Big perplexity wins, zero forgetting,
  instant — but it **cannot generate** correct outputs for novel inputs (a novel request's hidden
  state is as far from memory as random text, so the gate can't fire).
- **LoRA consolidation** = *generalization* (request→output mapping) baked into weights → correct
  generation on novel inputs.

The two together give the full capability: instant safe recall *and* durable generalization.
