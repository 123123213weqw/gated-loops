"""A looped transformer and dense ones, all from a random initialisation.

The retrofit runs inserted a pass into a model trained without it. This trains
the architectures themselves. The SmolLM-135M shape, hidden 576 with 9 heads
and its embeddings, with 24 distinct layers, with 12, and with 12 run twice:
random weights, the same tokens in the same order, the same optimiser and
schedule. Twelve layers run twice have the parameters of the 12-layer model
and the layer passes of the 24-layer one, so the two dense arms bracket the
loop. Against the 24-layer model it asks what a second pass is worth when it
costs no parameters; against the 12-layer model, what it is worth when it
costs no extra pass.

    python3 scratch_lm.py --tag dense24_s0 --layers 24 --arch dense
    python3 scratch_lm.py --tag dense12_s0 --layers 12 --arch dense
    python3 scratch_lm.py --tag loop12_s0 --layers 12 --arch loop --loops 2
    python3 scratch_lm.py --tag adj12_s0 --layers 12 --arch adjacent --loops 2

arch dense: the layers once. loop: the whole stack again. adjacent: each pair
of layers twice in a row (0,1,0,1,2,3,2,3,...). block: layers loop_start to
loop_end again, the rest once. Every arm is scored with use_cache off, because
the repeated modules carry their original layer indices.
"""

import argparse
import copy
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="/data/wangyue/models/SmolLM-135M", help="shape and tokenizer")
ap.add_argument("--arch", default="dense", choices=["dense", "loop", "adjacent", "block"])
ap.add_argument("--layers", type=int, default=24, help="distinct layers")
ap.add_argument("--loops", type=int, default=2)
ap.add_argument("--loop_start", type=int, default=0)
ap.add_argument("--loop_end", type=int, default=0, help="0: the last layer")
ap.add_argument("--pool", default="/data/wangyue/runs/math_scratch/pool.pt")
ap.add_argument("--valid", default="", help="validation blocks, when --valid_jsonl is not given")
ap.add_argument("--valid_jsonl", default="/data/wangyue/runs/math_scratch/valid.jsonl",
                help="held-out samples with prompt, solution and answer apart: the loss is taken on the solution")
ap.add_argument("--score_blocks", type=int, default=1024, help="the last blocks of the validation file")
ap.add_argument("--steps", type=int, default=20000)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--micro_bs", type=int, default=0, help="blocks per forward; 0 for the whole batch")
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--wd", type=float, default=0.1, help="weight decay on the hidden matrices")
ap.add_argument("--warmup", type=int, default=0, help="0: 3% of the steps")
ap.add_argument("--min_lr_ratio", type=float, default=0.1)
ap.add_argument("--clip", type=float, default=1.0)
ap.add_argument("--eval_every", type=int, default=500)
ap.add_argument("--eval_bs", type=int, default=32)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--compile", action="store_true")
ap.add_argument("--grad_ckpt", action="store_true")
ap.add_argument("--export_dir", default="", help="write the trained stack as a plain checkpoint here")
ap.add_argument("--out", default="/data/wangyue/runs/scratch")
ap.add_argument("--tag", default="run")
ap.add_argument("--device", default="cuda", help="cpu for a smoke test of the code path")
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
dev = args.device
torch.manual_seed(args.seed)
cfg = AutoConfig.from_pretrained(args.config)
cfg.num_hidden_layers = args.layers
cfg.use_cache = False
model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
layers = list(model.model.layers)
e = args.loop_end or len(layers)
if args.arch == "dense":
    seq = layers
elif args.arch == "loop":
    seq = layers * args.loops
elif args.arch == "adjacent":
    seq = [l for i in range(0, len(layers), 2) for _ in range(args.loops) for l in layers[i:i + 2]]
else:
    seq = layers[:args.loop_start] + layers[args.loop_start:e] * args.loops + layers[e:]
passes = len(seq)
model.model.layers = torch.nn.ModuleList(seq)
model.config.num_hidden_layers = passes
# GPT-2's rule for depth: the branches that add to the residual stream start
# smaller in a deeper stack. Counted in passes, which is the depth the signal sees.
with torch.no_grad():
    for layer in layers:
        for p in (layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight):
            p.mul_(1.0 / math.sqrt(2.0 * passes))
model.tie_weights()
model = model.to(dev)

emb = model.model.embed_tokens.weight
norms = [p for n, p in model.named_parameters() if p.dim() < 2]
matrices = [p for n, p in model.named_parameters() if p.dim() >= 2 and p is not emb]
groups = [{"params": matrices, "weight_decay": args.wd},
          {"params": norms + ([emb] if emb is not None else []), "weight_decay": 0.0}]
n_all = sum(p.numel() for p in model.parameters())
n_body = sum(p.numel() for p in matrices)
print(f"[{args.tag}] arch {args.arch} x{args.loops}: {len(layers)} distinct layers, {passes} passes; "
      f"{n_body / 1e6:.1f}M parameters in the body, {n_all / 1e6:.1f}M with the embeddings", flush=True)
opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), fused=dev == "cuda")
warmup = args.warmup or max(200, args.steps * 3 // 100)


def lr_lambda(st):
    if st < warmup:
        return (st + 1) / warmup
    p = (st - warmup) / max(1, args.steps - warmup)
    return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * p))


sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
fwd = torch.compile(model) if args.compile else model
if args.grad_ckpt:
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

pool = torch.load(args.pool, mmap=True)
tok = AutoTokenizer.from_pretrained(args.config)
eos = tok.eos_token_id
# held-out samples as (prompt tokens, solution tokens and the end of text)
rows = [json.loads(l) for l in open(args.valid_jsonl)] if args.valid_jsonl else None
enc = [(tok(r["prompt"])["input_ids"], tok(r["solution"])["input_ids"] + [eos]) for r in rows] if rows else None
by_len = sorted(range(len(enc)), key=lambda i: len(enc[i][0]) + len(enc[i][1])) if enc else None
valid = None if enc else torch.load(args.valid, mmap=True)[-args.score_blocks:].to(dev)
gen = torch.Generator().manual_seed(args.seed)
order, cursor = torch.randperm(pool.size(0), generator=gen), 0
logf = open(os.path.join(args.out, f"{args.tag}.jsonl"), "w")


def log(obj):
    logf.write(json.dumps(obj) + "\n")
    logf.flush()


@torch.no_grad()
def evaluate():
    """per-block losses, or per-sample mean losses over the solution tokens"""
    model.eval()
    if enc:
        per = [0.0] * len(enc)
        for i in range(0, len(by_len), args.eval_bs):
            idx = by_len[i:i + args.eval_bs]
            seqs = [[eos] + enc[j][0] + enc[j][1] for j in idx]
            x = torch.full((len(seqs), max(len(q) for q in seqs)), eos, dtype=torch.long, device=dev)
            for k, q in enumerate(seqs):
                x[k, :len(q)] = torch.tensor(q, device=dev)
            with torch.autocast(dev, dtype=torch.bfloat16):
                logits = fwd(x[:, :-1], use_cache=False).logits
            for k, j in enumerate(idx):
                n, start = len(enc[j][1]), len(enc[j][0]) + 1     # the first solution token's place in x
                per[j] = F.cross_entropy(logits[k, start - 1:start - 1 + n].float(), x[k, start:start + n]).item()
        model.train()
        return per
    per = []
    for i in range(0, len(valid), args.eval_bs):
        b = valid[i:i + args.eval_bs]
        with torch.autocast(dev, dtype=torch.bfloat16):
            logits = fwd(b, use_cache=False).logits
        per += F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                               b[:, 1:].reshape(-1), reduction="none").view(b.size(0), -1).mean(1).tolist()
    model.train()
    return [round(x, 4) for x in per]


def record(step, train_loss, t0):
    bl = evaluate()
    rec = {"step": step, "loss": train_loss, "min": round((time.time() - t0) / 60, 2),
           "val": {"n1": round(sum(bl) / len(bl), 4)}}
    if enc:
        rec["samples"] = [round(x, 4) for x in bl]
        tok_nll = sum(x * (len(enc[j][1])) for j, x in enumerate(bl)) / sum(len(enc[j][1]) for j in range(len(bl)))
        rec["val_tokens"] = round(tok_nll, 4)
    else:
        rec["blocks"] = {"n1": bl}
    log(rec)
    tr = f"{train_loss:.4f}" if train_loss is not None else "   --"
    extra = f" per token {rec['val_tokens']:.4f}" if enc else ""
    print(f"  step {step:6d} train {tr} n=1 {rec['val']['n1']:.4f}{extra} {rec['min']}min", flush=True)


log({"config": vars(args), "passes": passes, "params_body": n_body, "params_all": n_all})
t0 = time.time()
record(0, None, t0)
run, seen = 0.0, 0
for step in range(1, args.steps + 1):
    pieces = args.micro_bs or args.bs
    total = 0.0
    for _ in range(0, args.bs, pieces):
        if cursor + pieces > pool.size(0):
            order, cursor = torch.randperm(pool.size(0), generator=gen), 0
        b = pool[order[cursor:cursor + pieces]].to(dev, torch.long)
        cursor += pieces
        with torch.autocast(dev, dtype=torch.bfloat16):
            logits = fwd(b, use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                   b[:, 1:].reshape(-1))
        (loss * pieces / args.bs).backward()
        total += loss.item() * pieces / args.bs
        del loss, logits, b
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    run += total
    seen += 1
    if step % args.eval_every == 0 or step == args.steps:
        record(step, run / seen, t0)
        run, seen = 0.0, 0
logf.close()
if args.export_dir:
    # a plain file with one copy of the stack per pass, so that any engine can
    # load it and generate: the shared layers carry one layer index each
    cfg2 = copy.deepcopy(model.config)
    cfg2.num_hidden_layers, cfg2.use_cache = passes, True
    out = AutoModelForCausalLM.from_config(cfg2, dtype=torch.bfloat16)
    out.load_state_dict(model.state_dict())
    path = os.path.join(args.export_dir, args.tag)
    out.save_pretrained(path)
    tok.save_pretrained(path)
    print(f"  exported {path}", flush=True)
if args.compile:
    from torch._dynamo.utils import counters
    print(f"[{args.tag}] dynamo graphs {dict(counters['stats'])} frames {dict(counters['frames'])}", flush=True)
print(f"[{args.tag}] done", flush=True)
