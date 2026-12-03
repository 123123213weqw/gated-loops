"""Training pool and validation blocks for the from-scratch runs.

TinyStories, tokenised with the SmolLM-135M tokenizer, stories cut at their
end-of-text marker and each followed by one, 512-token blocks. The training
and validation files were cut from one stream and share stories, so every
training block that contains a 32-token window of any validation block is
dropped. The retrofit runs replaced such blocks by a neighbour to keep the
sampler's sequence; here the pool is read in order and nothing depends on its
size, so dropping is the cleaner rule.

    python3 scripts/scratch_pool.py --out /data/wangyue/runs/scratch
"""

import argparse
import os
import time

import numpy as np
import torch
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--tokenizer", default="/data/wangyue/models/SmolLM-135M")
ap.add_argument("--train", default="/data/wangyue/datasets/tinystories/train.txt")
ap.add_argument("--valid", default="/data/wangyue/datasets/tinystories/valid.txt")
ap.add_argument("--block", type=int, default=512)
ap.add_argument("--window", type=int, default=32)
ap.add_argument("--chunk", type=int, default=2000, help="training blocks hashed at a time")
ap.add_argument("--out", default="/data/wangyue/runs/scratch")
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.tokenizer)
eos = tok.eos_token_id


def blocks(path, name):
    """the file as blocks, one end-of-text token after every story"""
    with open(path) as f:
        docs = [d.strip() for d in f.read().split(tok.eos_token)]
    docs = [d for d in docs if d]
    out, t0 = [], time.time()
    for i in range(0, len(docs), 4000):
        for ids in tok(docs[i:i + 4000], add_special_tokens=False)["input_ids"]:
            out.append(np.asarray(ids + [eos], dtype=np.int32))
    flat = np.concatenate(out)
    n = len(flat) // args.block
    print(f"{name}: {len(docs)} stories, {len(flat) / 1e6:.1f}M tokens, {n} blocks "
          f"in {time.time() - t0:.0f}s", flush=True)
    return flat[: n * args.block].reshape(n, args.block)


def hashes(x, w):
    """rolling hash of every w-token window (scripts/decontaminate_pool.py)"""
    x = np.asarray(x).astype(np.uint64)
    m = len(x) - w + 1
    h = np.zeros(m, dtype=np.uint64)
    for j in range(w):
        h = h * np.uint64(1000003) + x[j:j + m]
    return h


def in_sorted(x, H):
    """is each element of x in H, a sorted array without repeats"""
    i = np.searchsorted(H, x)
    i[i == len(H)] = 0
    return H[i] == x


os.makedirs(args.out, exist_ok=True)
valid = blocks(args.valid, "validation")
train = blocks(args.train, "training")
k, bs = args.window, args.block
H = np.unique(hashes(valid.reshape(-1), k))
keep = np.ones(train.shape[0], dtype=bool)
for a in range(0, train.shape[0], args.chunk):
    b = min(a + args.chunk, train.shape[0])
    hit = np.flatnonzero(in_sorted(hashes(train[a:b].reshape(-1), k), H))
    if len(hit):                      # every block a matching window runs through
        keep[a + hit // bs] = False
        keep[a + (hit + k - 1) // bs] = False
print(f"dropped {int((~keep).sum())} of {train.shape[0]} training blocks "
      f"({(~keep).mean():.3%}) for sharing a {k}-token window with the validation text", flush=True)
pool = torch.from_numpy(train[keep])
torch.save(pool, f"{args.out}/pool.pt")
torch.save(torch.from_numpy(valid), f"{args.out}/valid.pt")
print(f"wrote {args.out}/pool.pt {tuple(pool.shape)} and valid.pt {tuple(valid.shape)}", flush=True)
