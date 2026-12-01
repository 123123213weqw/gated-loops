"""Build a validation file with no text that also exists in the training file.

The TinyStories train and valid files were cut from one stream: about 30% of
the validation stories appear verbatim in the training file, and because the
corpus is generated from templates, many more differ from a training story by a
few words while sharing long stretches.

Three passes, each stricter than the last:
  1. drop stories that are exact copies of a training story
  2. drop stories that share one 32-token window with the blocks the training
     runs read (the first 200000)
  3. verify the result by both measures

    python3 scripts/make_clean_valid.py --dir /data/wangyue/datasets/tinystories
"""

import argparse
import hashlib
import itertools
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import retrofit2 as R  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="/data/wangyue/datasets/tinystories")
ap.add_argument("--out", default="valid_clean.txt")
ap.add_argument("--model", default="/data/wangyue/models/SmolLM2-1.7B")
ap.add_argument("--cache", default="/data/wangyue/runs/cache")
ap.add_argument("--pool", type=int, default=200000, help="training blocks the runs read")
ap.add_argument("--blocks", type=int, default=16384, help="blocks to verify; the default is the whole file")
ap.add_argument("--window", type=int, default=32)
args = ap.parse_args()

SEP = "<|endoftext|>"
tag = os.path.basename(os.path.normpath(args.model))


def hashes(x, k):
    """rolling hash of every k-token window"""
    x = np.asarray(x).astype(np.uint64)
    n = len(x) - k + 1
    out = np.zeros(n, dtype=np.uint64)
    for j in range(k):
        out = out * np.uint64(1000003) + x[j:j + n]
    return out


def in_sorted(x, H):
    """is each element of x in H, a sorted array without repeats"""
    i = np.searchsorted(H, x)
    i[i == len(H)] = 0             # past the end: compare with the first entry, which differs
    return H[i] == x


def seen_fraction(text_ids, H):
    """fraction of tokens lying inside a window that is in H"""
    hit = in_sorted(hashes(text_ids, args.window), H)
    mask = np.zeros(len(text_ids), dtype=bool)
    for s in np.flatnonzero(hit):
        mask[s:s + args.window] = True
    return mask.mean()


h = lambda s: hashlib.md5(s.encode()).hexdigest()
prefix = lambda s: h(s.strip()[:200])

# stories and opening lines of the training file
full, heads = set(), set()
with open(f"{args.dir}/train.txt", encoding="utf-8", errors="ignore") as f:
    text = f.read()
n_train = 0
for part in text.split(SEP):
    s = part.strip()
    if s:
        n_train += 1
        full.add(h(s))
        heads.add(prefix(s))
del text

# pass 1: exact copies
with open(f"{args.dir}/valid.txt", encoding="utf-8", errors="ignore") as f:
    raw = f.read()
parts = [p for p in raw.split(SEP) if p.strip()]
# a stream cut from a longer one starts inside a story (here after a leading
# space); that first fragment is not a held-out example
if raw[:1].isspace():
    parts = parts[1:]
n_valid = len(parts)
kept = [p for p in parts if h(p.strip()) not in full and prefix(p.strip()) not in heads]
print(f"training stories {n_train}; validation stories {n_valid}")
print(f"pass 1: {n_valid - len(kept)} validation stories are exact copies of training stories, dropped")

# pass 2: shared stretches. Score the stories as one stream, separators
# included, because a window can run from the end of one story into the next,
# and the openings of these stories are formulaic.
tok = AutoTokenizer.from_pretrained(args.model)
pool = torch.load(f"{args.cache}/cache_{tag}_train_512.pt", mmap=True)[:args.pool]
H = np.unique(hashes(pool.reshape(-1).numpy(), args.window))
eos = tok.convert_tokens_to_ids(SEP)
n1 = len(kept)
for rounds in itertools.count(1):
    # Removing a story makes its neighbours adjacent, which can create a new
    # window across that join, so repeat until a round adds nothing.
    flat, starts, lengths = [], [], []
    for i, p in enumerate(kept):
        # each piece as it will stand in the file; the first loses its newline
        ids = tok(p.lstrip("\n") if i == 0 else p, add_special_tokens=False).input_ids
        starts.append(len(flat))
        lengths.append(len(ids))
        flat += ids + [eos]
    starts, ends = np.asarray(starts), np.asarray(starts) + np.asarray(lengths)
    hit = np.flatnonzero(in_sorted(hashes(np.asarray(flat), args.window), H))
    if not len(hit):
        break
    bad = np.zeros(len(kept), dtype=bool)
    for s in hit:
        # every story the window touches
        first = np.searchsorted(ends, s, side="right")
        last = np.searchsorted(ends, s + args.window - 1, side="right")
        bad[first:last + 1] = True
    kept = [p for p, b in zip(kept, bad) if not b]
final = kept
print(f"pass 2: {n1 - len(final)} more share a {args.window}-token stretch with the training pool, "
      f"dropped over {rounds} rounds")
with open(f"{args.dir}/{args.out}", "w", encoding="utf-8") as f:
    f.write(SEP.join(final).lstrip("\n"))

# pass 3: verify
with open(f"{args.dir}/{args.out}", encoding="utf-8") as f:
    again = [p.strip() for p in f.read().split(SEP) if p.strip()]
bad = sum(1 for s in again if h(s) in full or prefix(s) in heads)
print(f"check by story: {bad} of {len(again)} kept stories are in the training file")
ids = R.load_blocks(f"{args.dir}/{args.out}", tok, 512, limit=args.blocks)
old = torch.load(f"{args.cache}/cache_{tag}_valid_512.pt").reshape(-1).numpy()
for name, v in (("the validation text the runs scored", old),
                (f"the first {ids.shape[0]} blocks of {args.out}", ids.reshape(-1).numpy())):
    print(f"check by {args.window}-token window against the first {args.pool} training blocks: "
          f"{seen_fraction(v, H):.2%} of {len(v)} tokens, {name}")

# whatever is left, show it: a residual here means the filter and the check
# disagree about what a token is
v = ids.reshape(-1).numpy()
left = np.flatnonzero(in_sorted(hashes(v, args.window), H))
print(f"{len(left)} windows of {args.out} still match; the first three:")
for s in left[:3]:
    print("  ", repr(tok.decode(v[s:s + args.window].tolist()))[:170])
