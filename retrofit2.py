"""Middle-block loop retrofit, following the GLM-5.4 recipe.

Instead of looping the whole stack (which costs 2x compute and was the wrong
experiment), repeat only a contiguous middle block once:

    [prelude] + [middle] x loops + [coda]

At 30 layers, 10 middle layers looped twice = 40 passes (+33% compute), which
is the same proportion GLM-5.4 uses (106/78).

Variants
  control    no loop
  mid_fixed  middle block repeated, g = 1
  mid_gate   per-token multiplicative gate on the middle block update
  mid_rot    per-token rotation of the middle block update (norm-preserving,
             so it cannot be absorbed by rescaling the block output)
"""

import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class ScaleGate(nn.Module):
    def __init__(self, d, bias):
        super().__init__()
        self.ln = nn.LayerNorm(d, elementwise_affine=False)
        self.proj = nn.Linear(d, d)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, float(bias))

    def forward(self, h):
        return torch.sigmoid(self.proj(self.ln(h)))


class RotGate(nn.Module):
    def __init__(self, d, bias):
        super().__init__()
        self.ln = nn.LayerNorm(d, elementwise_affine=False)
        self.proj = nn.Linear(d, d // 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, float(bias))

    def forward(self, h):
        return math.pi * torch.sigmoid(self.proj(self.ln(h)))


def rotate_by(x, theta):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = torch.cos(theta), torch.sin(theta)
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


def load_blocks(path, tokenizer, block=512, limit=None, cache=None):
    if cache and os.path.exists(cache):
        ids = torch.load(cache)
        return ids[:limit] if limit else ids
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    chunks, total = [], 0
    for batch in pf.iter_batches(batch_size=512, columns=["text"]):
        text = "\n\n".join(t for t in batch.column("text").to_pylist() if t)
        ids = tokenizer(text, return_tensors="pt").input_ids[0]
        chunks.append(ids)
        total += ids.numel()
        if limit and total // block >= limit:
            break
        if not limit and total >= 200_000_000:
            break
    ids = torch.cat(chunks)
    n = ids.numel() // block
    ids = ids[: n * block].view(n, block)
    if limit:
        ids = ids[:limit]
    if cache:
        torch.save(ids, cache)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="SmolLM-135M")
    ap.add_argument("--train", default="data/wikitext103/train.parquet")
    ap.add_argument("--valid", default="data/wikitext103/valid.parquet")
    ap.add_argument("--variant", default="control",
                    choices=["control", "mid_fixed", "mid_gate", "mid_rot"])
    ap.add_argument("--loop_start", type=int, default=11)
    ap.add_argument("--loop_end", type=int, default=21)
    ap.add_argument("--loops", type=int, default=2)
    ap.add_argument("--gate_bias", type=float, default=4.0,
                    help="scale gate: +4 -> g~0.98 (near identity)")
    ap.add_argument("--rot_bias", type=float, default=-6.0,
                    help="rot gate: -6 -> theta~0.008 rad (near identity)")
    ap.add_argument("--gate_lr_mult", type=float, default=10.0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--eval_blocks", type=int, default=64)
    ap.add_argument("--max_train_blocks", type=int, default=20000)
    ap.add_argument("--out", default="runs/retrofit2")
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(dev)
    base = list(model.model.layers)
    nlayers = len(base)
    d = model.config.hidden_size
    s, e = args.loop_start, args.loop_end
    assert 0 <= s < e <= nlayers

    gated = args.variant in ("mid_gate", "mid_rot")
    gates = nn.ModuleList([
        (ScaleGate(d, args.gate_bias) if args.variant == "mid_gate"
         else RotGate(d, args.rot_bias))
        for _ in range(e - s)
    ]).to(dev)

    def seq(n):
        return base[:s] + base[s:e] * n + base[e:]

    def passes(n):
        return len(seq(n))

    def set_depth(n):
        model.model.layers = nn.ModuleList(seq(n))
        model.config.num_hidden_layers = len(seq(n))

    REC = {"on": False, "stats": {}}

    def make_hook(i):
        def fn(mod, inp, out):
            h_in = inp[0]
            h_out = out[0] if isinstance(out, tuple) else out
            delta = h_out - h_in
            if args.variant == "mid_gate":
                g = gates[i](h_in)
                new = h_in + g * delta
                if REC["on"]:
                    REC["stats"][i] = float(g.mean())
            elif args.variant == "mid_rot":
                th = gates[i](h_in)
                new = h_in + rotate_by(delta, th)
                if REC["on"]:
                    REC["stats"][i] = float((th / math.pi).mean())
            else:
                new = h_out
            return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
        return fn

    handles = []
    if args.variant != "control":
        for i, layer in enumerate(base[s:e]):
            handles.append(layer.register_forward_hook(make_hook(i)))

    set_depth(1 if args.variant == "control" else args.loops)

    other = [p for p in model.parameters() if p.requires_grad]
    param_groups = [{"params": other, "lr": args.lr, "weight_decay": 0.01}]
    if gated:
        param_groups.append({"params": list(gates.parameters()),
                             "lr": args.lr * args.gate_lr_mult,
                             "weight_decay": 0.0})
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    train_ids = load_blocks(args.train, tok, args.block, limit=args.max_train_blocks,
                            cache=f"{args.out}/cache_train_{args.block}.pt")
    valid_ids = load_blocks(args.valid, tok, args.block, limit=args.eval_blocks,
                            cache=f"{args.out}/cache_valid_{args.block}.pt")
    cur = 1 if args.variant == "control" else args.loops
    print(f"[{args.tag}] layers={nlayers} middle={s}:{e} loops={args.loops} "
          f"passes={passes(cur)} (+{100*(passes(cur)/nlayers-1):.0f}%) "
          f"gates={'off' if not gated else args.variant}", flush=True)

    @torch.no_grad()
    def evaluate():
        model.eval()
        out = {}
        for n in [1, 2, 3]:
            set_depth(n)
            losses = []
            for i in range(0, len(valid_ids), 8):
                b = valid_ids[i:i + 8].to(dev)
                logits = model(b).logits
                losses.append(F.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.size(-1)),
                    b[:, 1:].reshape(-1)).item())
            out[n] = sum(losses) / len(losses)
        set_depth(1 if args.variant == "control" else args.loops)
        model.train()
        return out

    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, f"{args.tag}.jsonl"), "w")

    def log(obj):
        logf.write(json.dumps(obj) + "\n")
        logf.flush()

    log({"config": vars(args), "passes": passes(args.loops)})
    t0 = time.time()
    run = 0.0
    gen = torch.Generator().manual_seed(0)
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(train_ids), (args.bs,), generator=gen)
        b = train_ids[idx].to(dev)
        logits = model(b).logits
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                               b[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in param_groups for p in g["params"]], 1.0)
        opt.step()
        run += loss.item()
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate()
            rec = {"step": step, "loss": run / args.eval_every,
                   "min": round((time.time() - t0) / 60, 2),
                   "val": {f"n{k}": round(v, 4) for k, v in ev.items()}}
            if gated:
                REC["stats"] = {}
                REC["on"] = True
                with torch.no_grad():
                    model(valid_ids[:8].to(dev))
                REC["on"] = False
                gv = list(REC["stats"].values())
                rec["gate"] = {"min": round(min(gv), 4), "max": round(max(gv), 4)}
            run = 0.0
            log(rec)
            print(f"  step {step:5d} train {rec['loss']:.4f} "
                  f"n=1 {ev[1]:.4f} n=2 {ev[2]:.4f} n=3 {ev[3]:.4f} "
                  f"{rec['min']}min", flush=True)

    for h in handles:
        h.remove()
    logf.close()
    print(f"[{args.tag}] done")


if __name__ == "__main__":
    main()
