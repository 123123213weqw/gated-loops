"""Retrofit experiment: take a pretrained LM, loop its existing layer stack,
optionally gate each layer's residual update, and keep training.

The loop is implemented by repeating the *same* layer modules in the model's
layer list, so HF's own attention/rotary/masking code stays untouched.  Gates
are forward hooks that rescale the layer delta, which keeps them orthogonal to
the loop mechanism.

Variants
  control     L=1, plain continued training
  loop_fixed  L=2, g=1
  loop_damped L=2, g=0.5 (the "training-free loop" damping recipe)
  loop_gate   L=2, learned state-dependent gate initialised at g0
"""

import argparse
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class Gate(nn.Module):
    def __init__(self, d, bias):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(d))
        self.b = nn.Parameter(torch.full((d,), float(bias)))
        self.ln = nn.LayerNorm(d, elementwise_affine=False)

    def forward(self, h):
        return torch.sigmoid(self.w * self.ln(h) + self.b)


def load_blocks(path, tokenizer, block=1024, limit=None, cache=None):
    """Tokenise in row-group chunks (bounded memory) and cache the result."""
    if cache and os.path.exists(cache):
        ids = torch.load(cache)
        return ids[:limit] if limit else ids

    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    chunks = []
    total = 0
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
                    choices=["control", "loop_fixed", "loop_damped", "loop_gate"])
    ap.add_argument("--loops", type=int, default=2)
    ap.add_argument("--damp", type=float, default=0.5)
    ap.add_argument("--g0", type=float, default=0.5, help="initial gate value")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--eval_blocks", type=int, default=64)
    ap.add_argument("--max_train_blocks", type=int, default=20000)
    ap.add_argument("--out", default="runs/retrofit")
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(dev)
    layers = list(model.model.layers)
    nlayers = len(layers)
    d = model.config.hidden_size

    gates = nn.ModuleList([Gate(d, torch.logit(torch.tensor(args.g0)).item())
                           for _ in range(nlayers)]).to(dev)
    gates_on = args.variant == "loop_gate"
    damp = args.damp if args.variant == "loop_damped" else 1.0
    if args.variant == "control":
        args.loops = 1

    def make_hook(i):
        def fn(mod, inp, out):
            h_in = inp[0]
            h_out = out[0] if isinstance(out, tuple) else out
            if gates_on:
                g = gates[i](h_in)
                if RECORD["on"]:
                    RECORD["stats"][i] = float(g.mean())
            else:
                g = damp
            new = h_in + g * (h_out - h_in)
            if isinstance(out, tuple):
                return (new,) + tuple(out[1:])
            return new
        return fn

    handles = []
    RECORD = {"on": False, "stats": {}}
    if args.variant != "control":
        for i, layer in enumerate(layers):
            handles.append(layer.register_forward_hook(make_hook(i)))

    base_layers = layers

    def set_loops(n):
        # transformers 5.x iterates self.layers[:config.num_hidden_layers],
        # so both the list and the config have to grow.
        model.model.layers = nn.ModuleList(base_layers * n)
        model.config.num_hidden_layers = len(base_layers) * n

    set_loops(args.loops)

    params = [p for p in model.parameters() if p.requires_grad]
    if gates_on:
        params += list(gates.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    train_ids = load_blocks(args.train, tok, args.block, limit=args.max_train_blocks,
                            cache=f"{args.out}/cache_train_{args.block}.pt")
    valid_ids = load_blocks(args.valid, tok, args.block, limit=args.eval_blocks,
                            cache=f"{args.out}/cache_valid_{args.block}.pt")
    print(f"[{args.tag}] layers={nlayers} d={d} loops={args.loops} "
          f"train_blocks={len(train_ids)} valid_blocks={len(valid_ids)} "
          f"gates={'on' if gates_on else 'off'}", flush=True)

    @torch.no_grad()
    def evaluate(max_loops=4):
        model.eval()
        out = {}
        for L in [1, 2, 3, 4][: max_loops + 1]:
            set_loops(L)
            losses = []
            for i in range(0, len(valid_ids), 8):
                b = valid_ids[i:i + 8].to(dev)
                logits = model(b).logits
                losses.append(F.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.size(-1)),
                    b[:, 1:].reshape(-1)).item())
            out[L] = sum(losses) / len(losses)
        set_loops(args.loops)
        model.train()
        return out

    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, f"{args.tag}.jsonl"), "w")

    def log(obj):
        logf.write(json.dumps(obj) + "\n")
        logf.flush()

    log({"config": vars(args)})
    t0 = time.time()
    run = 0.0
    g = torch.Generator().manual_seed(0)
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(train_ids), (args.bs,), generator=g)
        b = train_ids[idx].to(dev)
        logits = model(b).logits
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                               b[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        run += loss.item()
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate()
            rec = {"step": step, "loss": run / args.eval_every,
                   "min": round((time.time() - t0) / 60, 2),
                   "val": {str(k): round(v, 4) for k, v in ev.items()}}
            if gates_on:
                RECORD["stats"] = {}
                RECORD["on"] = True
                with torch.no_grad():
                    model(valid_ids[:8].to(dev))
                RECORD["on"] = False
                rec["gate"] = {str(k): round(v, 3) for k, v in RECORD["stats"].items()}
            run = 0.0
            log(rec)
            print(f"  step {step:5d} train {rec['loss']:.4f} "
                  f"val L1 {ev[1]:.4f} L2 {ev[2]:.4f} L3 {ev[3]:.4f} L4 {ev[4]:.4f} "
                  f"{rec['min']}min", flush=True)

    for h in handles:
        h.remove()
    logf.close()
    print(f"[{args.tag}] done")


if __name__ == "__main__":
    main()
