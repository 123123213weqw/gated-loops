#!/usr/bin/env python3
"""Measure the *original* (pretrained, untrained-for-our-task) standing of each
candidate: in-domain loss, MC benchmarks, and inference cost.

The inference cost is the axis that matters for the looped-vs-dense question:
a looped model trades memory for per-token compute, so quality has to be read
against compute-per-token and memory, not against parameter count.

    python3 measure.py --model /data/wangyue/models/Qwen_Qwen3-1.7B --tag qwen3-1.7b
    python3 measure.py --model ... --loop_start 10 --loop_end 20 --loops 2
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def build(model_dir, loop_start, loop_end, loops, dtype):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
    base = list(model.model.layers)
    n_params = sum(p.numel() for p in model.parameters())
    passes = len(base)
    if loop_end > loop_start:
        types = getattr(model.config, "layer_types", None)
        model.model.layers = torch.nn.ModuleList(
            base[:loop_start] + base[loop_start:loop_end] * loops + base[loop_end:])
        model.config.num_hidden_layers = len(model.model.layers)
        if types:
            model.config.layer_types = (list(types[:loop_start])
                                        + list(types[loop_start:loop_end]) * loops
                                        + list(types[loop_end:]))
        passes = len(model.model.layers)
    return model.cuda().eval(), tok, n_params, passes


@torch.no_grad()
def val_loss(model, tok, path, block=512, max_bytes=2_000_000, bs=4):
    """returns (loss per token, bits per byte) on exactly the same text.

    Per-token loss is not comparable across tokenizers, so the cross-model
    number is bits-per-byte, computed over every token of the same text.
    """
    buf, text = [], []
    with open(path) as f:
        for line in f:
            buf.append(line)
            if sum(len(b) for b in buf) > 200_000:
                text.append("".join(buf))
                buf = []
                if sum(len(t) for t in text) >= max_bytes:
                    break
    if buf:
        text.append("".join(buf))
    text = "".join(text)[:max_bytes]
    nbytes = len(text.encode())

    ids = tok(text, return_tensors="pt").input_ids[0]
    n = (ids.numel() // block) * block
    ids = ids[:n].view(-1, block)
    total = 0.0
    for i in range(0, len(ids), bs):
        b = ids[i:i + bs].cuda()
        logits = model(b).logits
        total += F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                 b[:, 1:].reshape(-1), reduction="sum").item()
    scored = ids.numel() - ids.size(0)          # one position per block is not scored
    return total / scored, total / (nbytes * 0.6931471805599453)


def mc_scores(model, tok, bench_dir, limit=200):
    from eval_mc import TASKS, score

    out = {}
    for name, (fname, reader) in TASKS.items():
        path = os.path.join(bench_dir, fname)
        if not os.path.exists(path):
            continue
        rows = reader(path)[:limit]
        cs = cm = 0
        for ctx, cands, gold in rows:
            s, m = score(model, tok, ctx, cands, "cuda")
            cs += int(max(range(len(s)), key=lambda i: s[i]) == gold)
            cm += int(max(range(len(m)), key=lambda i: m[i]) == gold)
        out[name] = {"acc": cs / len(rows), "acc_norm": cm / len(rows), "n": len(rows)}
    return out


def throughput(model, tok, seq=512, iters=5):
    ids = torch.randint(0, 1000, (1, seq), device="cuda")
    for _ in range(2):
        with torch.no_grad():
            model(ids)
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for _ in range(iters):
            model(ids)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / iters
    return seq / dt          # tokens/s for one sequence


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--data", default="/data/wangyue/datasets/tinystories/valid.txt")
    ap.add_argument("--bench_dir", default="/data/wangyue/datasets/bench")
    ap.add_argument("--loop_start", type=int, default=0)
    ap.add_argument("--loop_end", type=int, default=0)
    ap.add_argument("--loops", type=int, default=1)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model, tok, n_params, passes = build(args.model, args.loop_start,
                                         args.loop_end, args.loops, dtype)
    tag = args.tag or os.path.basename(os.path.normpath(args.model))
    rec = {"tag": tag, "params_B": round(n_params / 1e9, 3),
           "passes": passes, "compute_mult": round(passes / 28, 2)}
    loss, bpb = val_loss(model, tok, args.data)
    rec["val_loss"] = round(loss, 4)
    rec["bits_per_byte"] = round(bpb, 4)
    rec["mc"] = mc_scores(model, tok, args.bench_dir, args.limit)
    rec["tok_per_s"] = round(throughput(model, tok), 1)
    print(json.dumps(rec), flush=True)
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
