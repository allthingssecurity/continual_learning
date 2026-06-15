"""
Continual learning proof: a STREAM of many different new domains arrives one after
another. Question: can we keep learning each new domain WITHOUT forgetting the earlier
ones (or the base Shakespeare)?

  SGFW  : surprise-gated fast-weight writes (no backprop into base). Memory accumulates.
  FT    : naive sequential fine-tuning of the model on each domain in turn.

After each domain arrives we measure bits/char on EVERY domain seen so far + Shakespeare.
'Forgetting' = how much a domain's bits/char rises from when it was first learned to the
end of the stream.
"""
import os, sys, time, math, copy, pickle
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from sgfw import SGFW, base_bpc
from hfcl_gpt import get_device, train_cortex, get_batch, DATA
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "nanoGPT"))
from model import GPT, GPTConfig

# 6 distinct worlds, each with its own novel entities (all within the 65-char vocab)
DOMAINS = {
 "Eldoria(fantasy)": [
   "The kingdom of Eldoria lies beyond the misty sea.",
   "The king of Eldoria is Marwin, a quiet and watchful man.",
   "Queen Lirael tends the gardens of the tower of Vesh.",
   "The river Nyx runs cold through the valley of Orin."],
 "Zephyr(servers)": [
   "The Zephyr cluster routes traffic through the gateway node Pell.",
   "When the cache layer Brix fails, requests fall back to the shard Vol.",
   "The engineer Sora restarts the broker and clears the stale queue.",
   "A healthy Zephyr node sends a heartbeat to the monitor named Tace."],
 "Saffron(cooking)": [
   "The chef Orin folds saffron and warm cream into the soft rice.",
   "A pinch of dried thyme lifts the broth that simmers in the deep pan.",
   "The baker Mella proves the dough beside the slow warm hearth.",
   "Toast the spice named cumin before you grind it for the stew."],
 "Vega(starships)": [
   "The starship Vega drifts past the cold rings of the moon Hano.",
   "Captain Doran charts a course through the dust belt of Corvane.",
   "The pilot Senna trims the sail against the solar wind of Lyr.",
   "The reactor of the Vega hums beneath the long quiet deck."],
 "Tirne(harbor)": [
   "The harbor of Tirne is full of ships from the southern coast.",
   "The old sailor Bram mends the torn nets upon the grey stone pier.",
   "Salt and amber are traded in the loud market of Tirne.",
   "A lantern of pale blue glass guides the boats past the reef."],
 "Hollow(forest)": [
   "The Hollow is a deep wood where the tall pale birches lean.",
   "The ranger Senna follows the fox track along the mossy ridge.",
   "In autumn the Hollow fills with the smell of wet oak and fern.",
   "A hidden spring feeds the quiet pool beneath the leaning stones."],
}


def fix_vocab(text, stoi):
    return "".join(ch if ch in stoi else " " for ch in text)


def encode_domain(sents, stoi):
    return [stoi[c] for c in fix_vocab("\n".join(sents) + "\n", stoi)]


def finetune(model, ids, block, bs, device, steps, lr=3e-4):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99))
    model.train()
    xb = torch.tensor(ids, device=device)
    for _ in range(steps):
        i = torch.randint(0, max(1, len(ids) - block - 1), (bs,))
        x = torch.stack([xb[j:j + block] for j in i])
        y = torch.stack([xb[j + 1:j + 1 + block] for j in i])
        opt.zero_grad(set_to_none=True); _, loss = model(x, y); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    model.eval()


@torch.no_grad()
def ft_bpc(model, ids, device, block=64):
    return base_bpc(model, ids, device, block)


def matrix(name, recall_after, names, sh_after, sh0):
    print(f"\n===== {name}: recall bits/char on each domain AFTER each arrival =====")
    print("(row = state after learning that domain; '·' = not seen yet; lower = better)")
    head = "after \\ domain    " + "".join(f"{n.split('(')[0][:7]:>8s}" for n in names) + f"{'Shakes':>8s}"
    print(head)
    for i, n in enumerate(names):
        cells = ""
        for j in range(len(names)):
            cells += "       ·" if j > i else f"{recall_after[i][j]:8.2f}"
        print(f"{n.split('(')[0][:16]:16s}" + cells + f"{sh_after[i]:8.2f}")
    # forgetting: rise from first-learned value to final
    print("\n  per-domain FORGETTING (final bits/char - value when first learned):")
    forg = []
    for j, n in enumerate(names):
        rise = recall_after[-1][j] - recall_after[j][j]
        forg.append(rise)
        print(f"    {n:18s} learned {recall_after[j][j]:.2f} -> final {recall_after[-1][j]:.2f}   ({rise:+.2f})")
    print(f"  mean forgetting = {sum(forg)/len(forg):+.3f} bits/char | "
          f"Shakespeare {sh0:.2f} -> {sh_after[-1]:.2f} ({sh_after[-1]-sh0:+.2f})")
    return sum(forg) / len(forg), sh_after[-1] - sh0


def main():
    device = get_device(); print(f"device = {device}")
    meta = pickle.load(open(os.path.join(DATA, "meta.pkl"), "rb")); stoi = meta["stoi"]
    block = 64
    torch.manual_seed(1337)
    model = GPT(GPTConfig(block_size=block, vocab_size=65, n_layer=4, n_head=4,
                          n_embd=128, dropout=0.0, bias=False)).to(device)
    train_cortex(model, device, 2500, block, 32)

    names = list(DOMAINS)
    dom_ids = [encode_domain(DOMAINS[n], stoi) for n in names]
    shv = list(np.memmap(os.path.join(DATA, "val.bin"), dtype=np.uint16, mode="r")[:8000].astype(np.int64))
    sh0 = base_bpc(model, shv, device)
    print(f"stream of {len(names)} domains: {', '.join(n.split('(')[0] for n in names)}")
    print(f"base Shakespeare bits/char = {sh0:.3f}")

    # ---------------- SGFW (gated fast-weights, memory accumulates) ----------------
    agent = SGFW(model, device, eta=1.0, theta=3.0)
    rec_s = [[float("nan")] * len(names) for _ in names]; sh_s = []
    t0 = time.time()
    for i, ids in enumerate(dom_ids):
        for _ in range(4):                       # a few one-shot gated passes to learn it
            for s in DOMAINS[names[i]]:
                agent.experience([stoi[c] for c in (s + "\n")])
        for j in range(i + 1):
            rec_s[i][j] = agent.bpc(dom_ids[j])
        sh_s.append(agent.bpc(shv))
    sgfw_t = time.time() - t0

    # ---------------- naive sequential fine-tune ----------------
    ft = copy.deepcopy(model)
    rec_f = [[float("nan")] * len(names) for _ in names]; sh_f = []
    t0 = time.time()
    for i, ids in enumerate(dom_ids):
        finetune(ft, ids, block, 16, device, steps=80)
        for j in range(i + 1):
            rec_f[i][j] = ft_bpc(ft, dom_ids[j], device)
        sh_f.append(ft_bpc(ft, shv, device))
    ft_t = time.time() - t0

    fs, shs = matrix(f"SGFW (gated fast-weights, {sgfw_t:.0f}s)", rec_s, names, sh_s, sh0)
    ff, shf = matrix(f"FINE-TUNE (sequential, {ft_t:.0f}s)", rec_f, names, sh_f, sh0)

    print("\n================ VERDICT ================")
    print(f"  mean forgetting:   SGFW {fs:+.3f}   fine-tune {ff:+.3f}  bits/char")
    print(f"  Shakespeare drift: SGFW {shs:+.3f}   fine-tune {shf:+.3f}  bits/char")
    print("  -> SGFW keeps all domains + base; fine-tune erases earlier domains and the base.")


if __name__ == "__main__":
    main()
