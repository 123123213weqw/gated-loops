"""Which blocks of the scored text have a near-duplicate in the training pool?

For each validation block, whether any of its 32-token windows also occurs in
the pool the training runs sample from. Used to split an old-versus-new
comparison of per-block losses into scored text the pool contained stretches of
and scored text it did not: a loss the old runs owed to contamination should
sit in the first group.

    python3 scripts/scored_overlap.py --cache /data/wangyue/runs/cache --tag SmolLM2-1.7B
"""

import argparse
import json

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="/data/wangyue/runs/cache")
ap.add_argument("--tag", default="SmolLM2-1.7B")
ap.add_argument("--block", type=int, default=512)
ap.add_argument("--blocks", type=int, default=512)
ap.add_argument("--window", type=int, default=32)
ap.add_argument("--pool_file", default="", help="the pool to compare with; default is the original")
ap.add_argument("--out", default="")
args = ap.parse_args()

src = args.pool_file or f"{args.cache}/cache_{args.tag}_train_{args.block}.pt"
pool = torch.load(src, mmap=True)
valid = torch.load(f"{args.cache}/cache_{args.tag}_valid_{args.block}.pt")[:args.blocks]
k = args.window


def hashes(x):
    x = np.asarray(x).astype(np.uint64)
    n = len(x) - k + 1
    h = np.zeros(n, dtype=np.uint64)
    for j in range(k):
        h = h * np.uint64(1000003) + x[j:j + n]
    return h


# windows of each scored block, windows inside the block only
per_block = [hashes(valid[i].numpy()) for i in range(valid.size(0))]
scored = np.unique(np.concatenate(per_block))
found = np.zeros(len(scored), dtype=bool)
flat = pool.reshape(-1).numpy()
step = 1024 * args.block
for a in range(0, len(flat), step):
    hs = np.sort(hashes(flat[a:a + step + k - 1]))
    i = np.searchsorted(hs, scored)
    i[i == len(hs)] = 0
    found |= hs[i] == scored

flag = []
for h in per_block:
    i = np.searchsorted(scored, h)
    flag.append(bool(found[i].any()))
out = args.out or f"{args.cache}/{args.tag}_scored_blocks_in_pool.json"
json.dump({"pool": src, "window": k, "blocks": flag}, open(out, "w"))
print(f"{sum(flag)} of {len(flag)} scored blocks have a {k}-token window in {src.split('/')[-1]}")
print(f"by 64-block slice: " + "  ".join(f"{a}-{a+63}: {sum(flag[a:a+64]):2d}" for a in range(0, len(flag), 64)))
print("wrote", out)
