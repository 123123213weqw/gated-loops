"""How much of the scored validation text did each run actually see in training?

The TinyStories train and valid files were cut from one stream, so some
validation stories also exist in the training file. What matters for a reported
loss is narrower than that: the run only ever reads the first `max_train_blocks`
blocks of the training file, and only the blocks its seeded sampler drew.

This replays the sampler of retrofit2.py (same generator, same seed, same call
order), collects every training block a run drew, and looks for each 32-token
window of the scored validation text inside them.

    python3 scripts/contamination.py --cache /data/wangyue/runs/cache --tag SmolLM2-1.7B
"""

import argparse

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="/data/wangyue/runs/cache")
ap.add_argument("--tag", default="SmolLM2-1.7B")
ap.add_argument("--block", type=int, default=512)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--window", type=int, default=32)
ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
ap.add_argument("--steps", type=int, nargs="*", default=[2000, 3086, 3600])
args = ap.parse_args()

train = torch.load(f"{args.cache}/cache_{args.tag}_train_{args.block}.pt", mmap=True)
valid = torch.load(f"{args.cache}/cache_{args.tag}_valid_{args.block}.pt")
n_train = train.size(0)
V = valid.reshape(-1).numpy()
print(f"train pool {tuple(train.shape)}  scored validation {tuple(valid.shape)}")


def drawn(seed, steps):
    """the block indices retrofit2.py draws: one randint per step, seeded once"""
    gen = torch.Generator().manual_seed(seed)
    return torch.cat([torch.randint(0, n_train, (args.bs,), generator=gen)
                      for _ in range(steps)]).numpy()


def hashes(x, k):
    x = x.astype(np.uint64)
    n = len(x) - k + 1
    h = np.zeros(n, dtype=np.uint64)
    for j in range(k):
        h = h * np.uint64(1000003) + x[j:j + n]
    return h


def in_sorted(x, H):
    """is each element of x in H, a sorted array without repeats"""
    i = np.searchsorted(H, x)
    i[i == len(H)] = 0             # past the end: compare with the first entry, which differs
    return H[i] == x


def covered(idx, k):
    """(fraction of scored tokens inside a seen k-gram, blocks with any hit)"""
    uniq = np.unique(idx)                       # sorted, so neighbours stay neighbours
    H = np.unique(hashes(train[uniq].reshape(-1).numpy(), k))
    hit = in_sorted(hashes(V, k), H)
    mask = np.zeros(len(V), dtype=bool)
    starts = np.flatnonzero(hit)
    for s in starts:
        mask[s:s + k] = True
    per_block = mask[:valid.size(0) * valid.size(1)].reshape(valid.shape).any(1)
    return mask.mean(), per_block.mean(), len(uniq) / n_train, int(hit.sum())


k = args.window
print(f"\n{k}-token windows found verbatim in the blocks the run drew")
print(f"{'seed':>4s} {'steps':>6s} {'pool seen':>9s} {'scored tokens seen':>18s} "
      f"{'blocks touched':>15s} {'windows':>8s}")
for seed in args.seeds:
    for steps in args.steps:
        tok, blk, pool, win = covered(drawn(seed, steps), k)
        print(f"{seed:4d} {steps:6d} {pool:9.1%} {tok:18.2%} {blk:15.1%} {win:8d}")

print("\nupper bound: if the whole pool had been read")
tok, blk, pool, win = covered(np.arange(n_train), k)
print(f"{'all':>4s} {'-':>6s} {pool:9.1%} {tok:18.2%} {blk:15.1%} {win:8d}")

long = 128
tok, blk, _, win = covered(np.arange(n_train), long)
print(f"\nof which in stretches of {long} tokens or more (whole pool): {tok:.2%} of scored tokens")
