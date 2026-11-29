"""Build a tokenised cache with a given number of blocks, without training."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import AutoTokenizer

from retrofit2 import load_blocks

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--blocks", type=int, required=True)
ap.add_argument("--block", type=int, default=512)
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(args.model)
mtag = os.path.basename(os.path.normpath(args.model))
stem = f"{mtag}_{os.path.splitext(os.path.basename(args.data))[0]}"
cache = f"{args.out}/cache_{stem}_{args.block}.pt"
ids = load_blocks(args.data, tok, args.block, limit=args.blocks, cache=cache)
print(f"{cache}: {ids.shape[0]} blocks x {args.block} = {ids.numel()/1e6:.1f}M tokens",
      flush=True)
