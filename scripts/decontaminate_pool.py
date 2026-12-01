"""Take out of the training pool every block that shares a window with the text
the runs are scored on.

Removing the overlapping stories from the validation file instead takes out
the typical ones: a scored block with a near-duplicate in the pool reads at
1.27 at step 250 and one without at 1.42, before the model has been trained on
either. What is left is harder, by about 0.015 over a comparable span. (A
first reading of 0.28 was mostly another effect: the 128 blocks the earlier
runs scored are the easiest part of the validation file, 1.11 against 1.46 for
the next 384 blocks.) Either way the validation text stays as it was and the
training pool is cleaned. A flagged block is replaced by its nearest unflagged
neighbour, which keeps the pool at the same size: the sampler's index sequence
is unchanged, so a run with a given seed draws the same blocks in the same
order as before, except at the flagged positions.

    python3 scripts/decontaminate_pool.py --cache /data/wangyue/runs/cache --tag SmolLM2-1.7B
"""

import argparse
import os

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="/data/wangyue/runs/cache")
ap.add_argument("--tag", default="SmolLM2-1.7B")
ap.add_argument("--block", type=int, default=512)
ap.add_argument("--score_blocks", type=int, default=512, help="validation blocks the runs score")
ap.add_argument("--window", type=int, default=32)
ap.add_argument("--chunk", type=int, default=1024, help="pool blocks processed at a time")
ap.add_argument("--out", default="")
args = ap.parse_args()

src = f"{args.cache}/cache_{args.tag}_train_{args.block}.pt"
out = args.out or f"{args.cache}/cache_{args.tag}_train_{args.block}_decontam.pt"
pool = torch.load(src, mmap=True)
valid = torch.load(f"{args.cache}/cache_{args.tag}_valid_{args.block}.pt")
assert valid.size(0) >= args.score_blocks, (
    f"the validation cache holds {valid.size(0)} blocks, fewer than the {args.score_blocks} "
    "the runs score; rebuild it without a limit first")
n, k = pool.size(0), args.window
print(f"pool {tuple(pool.shape)}  scored text {args.score_blocks} blocks "
      f"({args.score_blocks * args.block} tokens)  window {k}")


def hashes(x, w):
    """rolling hash of every w-token window"""
    x = np.asarray(x).astype(np.uint64)
    m = len(x) - w + 1
    h = np.zeros(m, dtype=np.uint64)
    for j in range(w):
        h = h * np.uint64(1000003) + x[j:j + m]
    return h


def in_sorted(x, H):
    """is each element of x in H, a sorted array without repeats"""
    i = np.searchsorted(H, x)
    i[i == len(H)] = 0             # past the end: compare with the first entry, which differs
    return H[i] == x


score = valid[:args.score_blocks].reshape(-1).numpy()
H = np.unique(hashes(score, k))

# which pool tokens lie inside a window that is also in the scored text
flat = pool.reshape(-1).numpy()
total = flat.shape[0]
diff = np.zeros(total + 1, dtype=np.int32)
step = args.chunk * args.block
found = []
for a in range(0, total, step):
    b = min(a + step, total)
    h = hashes(flat[a:b + k - 1], k)
    m = in_sorted(h, H)
    hit = np.flatnonzero(m) + a
    np.add.at(diff, hit, 1)
    np.add.at(diff, hit + k, -1)
    found.append(h[m])
covered = np.cumsum(diff[:-1]) > 0
flagged = covered.reshape(n, args.block).any(1)
print(f"distinct {k}-token windows of the scored text that occur in the old pool: "
      f"{np.unique(np.concatenate(found)).size} of {H.size}")
print(f"pool tokens in such a window: {covered.mean():.3%}")
print(f"pool blocks flagged: {int(flagged.sum())} of {n} ({flagged.mean():.3%})")

flag_idx = np.flatnonzero(flagged)
clean_idx = np.flatnonzero(~flagged)
right = np.clip(np.searchsorted(clean_idx, flag_idx), 0, len(clean_idx) - 1)
left = np.clip(right - 1, 0, len(clean_idx) - 1)
nearer = np.where(np.abs(clean_idx[left] - flag_idx) < np.abs(clean_idx[right] - flag_idx), left, right)
repl = clean_idx[nearer]

new = pool.clone()
new[flag_idx] = pool[repl]
torch.save(new, out)
print(f"wrote {out}: {tuple(new.shape)}; {len(np.unique(repl))} distinct blocks used as replacements")

# replay the sampler of retrofit2.py on the new pool and count what it would see
new = torch.load(out, mmap=True)
for seed in (0, 1, 2):
    gen = torch.Generator().manual_seed(seed)
    idx = torch.cat([torch.randint(0, n, (8,), generator=gen) for _ in range(3600)]).numpy()
    uniq = np.unique(idx)
    seen = in_sorted(hashes(new[uniq].reshape(-1).numpy(), k), H).sum()
    print(f"seed {seed}: 3600 steps draw {len(uniq)} distinct blocks; "
          f"{k}-token windows of the scored text among them: {int(seen)}")
