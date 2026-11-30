"""Which layers does the model actually depend on?

Skip one layer at a time (identity instead of its output) and measure the
validation-loss increase. The loop window should probably sit where the model
is most sensitive, not at an arbitrary middle band.

    python3 layer_importance.py --model /data/wangyue/models/Qwen_Qwen3-1.7B
"""

import argparse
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
                t = "".join(buf)
                ids = tok(t).input_ids
                chunks.extend(ids)
                total += len(ids)
                buf = []
                if total >= nblocks * block:
                    break
    ids = torch.tensor(chunks[: nblocks * block]).view(nblocks, block)
    return ids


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/wangyue/models/Qwen_Qwen3-1.7B")
    ap.add_argument("--data", default="/data/wangyue/datasets/tinystories/valid.txt")
    ap.add_argument("--nblocks", type=int, default=16)
    ap.add_argument("--out", default="/data/wangyue/runs/layer_importance.jsonl")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model,
                                                 dtype=torch.bfloat16).cuda().eval()
    ids = load_text(args.data, tok, nblocks=args.nblocks)
    base = loss_of(model, ids)
    print(f"baseline loss {base:.4f} over {len(ids)} blocks", flush=True)

    layers = list(model.model.layers)
    rows = []
    for i in range(len(layers)):
        # skip layer i by making it identity
        def skip(mod, inp, out, _i=i):
            h = inp[0]
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        h = layers[i].register_forward_hook(skip)
        d = loss_of(model, ids) - base
        h.remove()
        rows.append((i, d))
        print(f"layer {i:2d}  +{d:+.4f}", flush=True)

    with open(args.out, "a") as f:
        f.write(json.dumps({"model": args.model, "baseline": base,
                            "delta": [[i, round(d, 4)] for i, d in rows]}) + "\n")
    top = sorted(rows, key=lambda r: -r[1])[:8]
    print("most important:", [(i, round(d, 3)) for i, d in top], flush=True)


if __name__ == "__main__":
    main()
