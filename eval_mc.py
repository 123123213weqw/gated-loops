#!/usr/bin/env python3
"""Multiple-choice benchmark by log-likelihood, with optional middle-block looping.

No lm-eval dependency: each benchmark is scored as "which candidate continuation
does the model assign higher probability to", both raw-summed and length
normalised. That is the standard acc / acc_norm pair.

    python3 eval_mc.py --model /data/wangyue/models/SmolLM2-1.7B --limit 400
    python3 eval_mc.py --model ... --loop_start 8 --loop_end 16 --loops 2
"""

import argparse
import os

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def read_rows(path):
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


# ---------------------------------------------------------------- task formats
def arc_easy(path):
    out = []
    for r in read_rows(path):
        ch = r["choices"]
        texts = ch["text"] if isinstance(ch, dict) else [c["text"] for c in ch]
        labels = (ch["label"] if isinstance(ch, dict) else [c["label"] for c in ch])
        key = r["answerKey"]
        gold = labels.index(key) if key in labels else int(key) - 1
        out.append((r["question"], list(texts), gold))
    return out


def hellaswag(path):
    out = []
    for r in read_rows(path):
        out.append((r["ctx"], list(r["endings"]), int(r["label"])))
    return out


def winogrande(path):
    out = []
    for r in read_rows(path):
        s = r["sentence"]
        opts = [s.replace("_", r["option1"]), s.replace("_", r["option2"])]
        out.append(("", opts, int(r["answer"]) - 1))
    return out


TASKS = {
    "arc_easy": ("arc_easy.parquet", arc_easy),
    "hellaswag": ("hellaswag.parquet", hellaswag),
    "winogrande": ("winogrande.parquet", winogrande),
}


def score(model, tok, ctx, cands, dev):
    """mean and summed log-prob of each candidate given ctx"""
    best_sum, best_mean = [], []
    for cand in cands:
        c_ids = tok(cand, add_special_tokens=False).input_ids or [tok.eos_token_id]
        ctx_ids = tok(ctx, add_special_tokens=False).input_ids if ctx else []
        ids = torch.tensor([ctx_ids + c_ids], device=dev)
        with torch.no_grad():
            logits = model(ids).logits
        lp = F.log_softmax(logits[0, :-1].float(), dim=-1)
        tgt = ids[0, 1:]
        start = len(ctx_ids) - 1
        tok_lp = lp[start:, :].gather(1, tgt[start:].unsqueeze(1)).squeeze(1)
        best_sum.append(tok_lp.sum().item())
        best_mean.append(tok_lp.mean().item())
    return best_sum, best_mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/wangyue/models/SmolLM2-1.7B")
    ap.add_argument("--bench_dir", default="/data/wangyue/datasets/bench")
    ap.add_argument("--tasks", default="arc_easy,hellaswag,winogrande")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--loop_start", type=int, default=0)
    ap.add_argument("--loop_end", type=int, default=0)
    ap.add_argument("--loops", type=int, default=1)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    args = ap.parse_args()

    dev = "cuda"
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(dev)
    model.eval()

    base = list(model.model.layers)
    if args.loop_end > args.loop_start:
        seq = base[:args.loop_start] + base[args.loop_start:args.loop_end] * args.loops \
              + base[args.loop_end:]
        model.model.layers = torch.nn.ModuleList(seq)
        model.config.num_hidden_layers = len(seq)
    passes = len(model.model.layers)
    print(f"params {sum(p.numel() for p in model.parameters())/1e9:.2f}B  "
          f"passes {passes}  layers {len(base)}  dtype {args.dtype}", flush=True)

    for name in args.tasks.split(","):
        fname, reader = TASKS[name]
        path = os.path.join(args.bench_dir, fname)
        if not os.path.exists(path):
            print(f"{name:11s} missing {path}")
            continue
        rows = reader(path)[:args.limit]
        n = correct_sum = correct_mean = 0
        for ctx, cands, gold in rows:
            s, m = score(model, tok, ctx, cands, dev)
            correct_sum += int(max(range(len(s)), key=lambda i: s[i]) == gold)
            correct_mean += int(max(range(len(m)), key=lambda i: m[i]) == gold)
            n += 1
        print(f"{name:11s} acc {correct_sum/n:.4f}  acc_norm {correct_mean/n:.4f}  "
              f"n={n}", flush=True)


if __name__ == "__main__":
    main()
