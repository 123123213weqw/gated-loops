"""Scan every layer and every contiguous window: does duplicating it help?

Two different questions, two scans:

  ablation  -- skip layer i, loss goes up if the model depends on it
  duplicate -- run layer i (or a window) twice, loss goes DOWN if the model
               benefits from extra computation at that point

The duplicate scan is the one that matters for looping: it measures, without any
training, where an extra pass would pay.

    python3 scan_layers.py --model /data/wangyue/models/Qwen_Qwen3-1.7B
"""

import argparse
import copy
import json

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_text(path, tok, block=512, nblocks=16):
    chunks, total = [], 0
    with open(path) as f:
        buf = []
        for line in f:
            buf.append(line)
            if sum(len(b) for b in buf) > 200_000:
                ids = tok("".join(buf)).input_ids
                chunks.extend(ids)
                total += len(ids)
                buf = []
                if total >= nblocks * block:
                    break
    return torch.tensor(chunks[: nblocks * block]).view(nblocks, block)


@torch.no_grad()
def loss_of(model, ids, bs=4):
    total, n = 0.0, 0
    for i in range(0, len(ids), bs):
        b = ids[i:i + bs].cuda()
        logits = model(b).logits
        total += F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                 b[:, 1:].reshape(-1), reduction="sum").item()
        n += b.numel() - b.size(0)
    return total / n


def set_layers(model, seq, types):
    model.model.layers = torch.nn.ModuleList(seq)
    model.config.num_hidden_layers = len(seq)
    if types is not None:
        model.config.layer_types = list(types)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/wangyue/models/Qwen_Qwen3-1.7B")
    ap.add_argument("--data", default="/data/wangyue/datasets/tinystories/valid.txt")
    ap.add_argument("--nblocks", type=int, default=16)
    ap.add_argument("--window", type=int, default=4, help="window length to duplicate")
    ap.add_argument("--out", default="/data/wangyue/runs/scan_layers.jsonl")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model,
                                                 dtype=torch.bfloat16).cuda().eval()
    ids = load_text(args.data, tok, nblocks=args.nblocks)
    base_seq = list(model.model.layers)
    orig_types = getattr(model.config, "layer_types", None)
    base_types = list(orig_types) if orig_types else None
    nlayers = len(base_seq)

    base = loss_of(model, ids)
    print(f"baseline {base:.4f}  layers {nlayers}", flush=True)

    per_layer = []
    for i in range(nlayers):
        t = (base_types[:i] + [base_types[i], base_types[i]] + base_types[i + 1:]
             if base_types else None)
        set_layers(model, base_seq[:i] + [base_seq[i], base_seq[i]] + base_seq[i + 1:], t)
        d = loss_of(model, ids) - base
        per_layer.append((i, round(d, 4)))
        print(f"dup layer {i:2d}  {d:+.4f}", flush=True)

    per_window = []
    w = args.window
    for s in range(0, nlayers - w + 1):
        seg = base_seq[s:s + w]
        ts = (base_types[:s] + base_types[s:s + w] * 2 + base_types[s + w:]
              if base_types else None)
        set_layers(model, base_seq[:s] + seg + seg + base_seq[s + w:], ts)
        d = loss_of(model, ids) - base
        per_window.append((s, round(d, 4)))
        print(f"dup window {s:2d}-{s+w-1:2d}  {d:+.4f}", flush=True)

    set_layers(model, base_seq, base_types)
    with open(args.out, "a") as f:
        f.write(json.dumps({"model": args.model, "baseline": base,
                            "per_layer": per_layer, "per_window": per_window,
                            "window": w}) + "\n")
    best_l = sorted(per_layer, key=lambda r: r[1])[:5]
    best_w = sorted(per_window, key=lambda r: r[1])[:5]
    print("best single layers:", best_l)
    print("best windows:", best_w)


if __name__ == "__main__":
    main()
