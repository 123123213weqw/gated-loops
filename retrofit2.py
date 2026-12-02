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
        obj = torch.load(cache)
        # caches written since the mixed corpus are {"ids", "complete"}; older
        # ones are bare tensors and may have been built for a smaller request
        ids, whole = (obj["ids"], True) if isinstance(obj, dict) else (obj, False)
        if limit is None or ids.size(0) >= limit:
            return ids[:limit] if limit else ids
        if whole:
            print(f"[load_blocks] {cache} holds the whole corpus, {ids.size(0)} blocks; "
                  f"{limit} were asked for", flush=True)
            return ids
        # written for a smaller request. A longer one would silently be scored on
        # fewer blocks than it asked for, so read again and replace the file
        # atomically: another arm may be reading it. (An earlier version deleted
        # it first, and three arms starting together lost the 80M-token cache.)
        print(f"[load_blocks] {cache} holds {ids.size(0)} blocks, fewer than the {limit} asked "
              "for; building it again", flush=True)
    chunks, total = [], 0

    def take(text):
        nonlocal total
        ids = tokenizer(text, return_tensors="pt").input_ids[0]
        chunks.append(ids)
        total += ids.numel()

    if not path.endswith(".parquet"):
        # plain corpus: stream it, stories separated by blank lines
        buf = []
        with open(path) as f:
            for line in f:
                buf.append(line)
                if sum(len(b) for b in buf) >= 400_000:
                    take("".join(buf))
                    buf = []
                    if limit and total // block >= limit:
                        break
                    if not limit and total >= 200_000_000:
                        break
        if buf and not (limit and total // block >= limit):
            take("".join(buf))
    else:
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=512, columns=["text"]):
            take("\n\n".join(t for t in batch.column("text").to_pylist() if t))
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
        tmp = f"{cache}.tmp{os.getpid()}"
        torch.save({"ids": ids, "complete": limit is None}, tmp)
        os.replace(tmp, cache)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="SmolLM-135M")
    ap.add_argument("--train", default="data/wikitext103/train.parquet")
    ap.add_argument("--valid", default="data/wikitext103/valid.parquet")
    ap.add_argument("--variant", default="control",
                    choices=["control", "mid_fixed", "mid_gate", "mid_rot", "mid_zero"],
                    help="mid_zero: the block twice, the second run behind a gate that starts at zero")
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
    ap.add_argument("--eval_blocks", type=int, default=256)
    ap.add_argument("--optim", default="adamw", choices=["adamw", "adafactor"])
    ap.add_argument("--amp", action="store_true", help="bf16 autocast (fp32 master weights)")
    ap.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing")
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    ap.add_argument("--eval_bs", type=int, default=4, help="blocks per eval forward")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--unshare", action="store_true",
                    help="duplicate the looped block instead of sharing weights")
    ap.add_argument("--loops_random", default="",
                    help="comma list of loop counts to sample per step, e.g. 1,2,3")
    ap.add_argument("--sched", default="const", choices=["const", "cosine"])
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--min_lr_ratio", type=float, default=0.1)
    ap.add_argument("--save_final", default="", help="path to save the trained weights")
    ap.add_argument("--eval_depths", type=int, default=3,
                    help="how many loop depths to evaluate (1 = training depth only)")
    ap.add_argument("--max_train_blocks", type=int, default=20000)
    ap.add_argument("--train_cache", default="",
                    help="use this file as the training-block cache instead of the one derived "
                         "from the model and corpus names, e.g. a decontaminated pool")
    ap.add_argument("--sequential", action="store_true",
                    help="read the training blocks in a shuffled order instead of sampling with replacement")
    ap.add_argument("--valid_cache", default="", help="as --train_cache, for the validation blocks")
    ap.add_argument("--export_at", default="", help="steps at which to write a plain HF checkpoint, e.g. 6000,12207")
    ap.add_argument("--export_dir", default="")
    ap.add_argument("--out", default="runs/retrofit2")
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(dev)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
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

    import copy

    def tied_copy(layer):
        """a second module object over the same parameters"""
        cp = copy.deepcopy(layer)
        orig = dict(layer.named_parameters())
        for name in list(dict(cp.named_parameters())):
            mod, parts = cp, name.split(".")
            for q in parts[:-1]:
                mod = getattr(mod, q)
            setattr(mod, parts[-1], orig[name])
        return cp

    # "mid_zero": the block runs twice, and the second run's two residual
    # branches are each multiplied by a vector that starts at zero. So the
    # model is exactly the dense model until training moves the gate, and how
    # far the gate moves is a direct reading of whether the extra pass is used.
    second = [tied_copy(l) for l in base[s:e]] if args.variant == "mid_zero" else []
    assert not second or args.loops == 2, "mid_zero runs the block exactly twice"
    zero_gates = nn.ParameterList(
        [nn.Parameter(torch.zeros(d, device=dev)) for _ in range(2 * len(second))])

    def scale_hook(g):
        def fn(mod, inp, out):
            if isinstance(out, tuple):
                return (out[0] * g,) + tuple(out[1:])
            return out * g
        return fn

    for j, cp in enumerate(second):
        cp.self_attn.register_forward_hook(scale_hook(zero_gates[2 * j]))
        cp.mlp.register_forward_hook(scale_hook(zero_gates[2 * j + 1]))

    unshared = {}
    if args.unshare and args.loops > 1:
        # distinct copies of the middle block: same compute, no weight sharing
        unshared[args.loops] = base[:s] + [copy.deepcopy(l) for _ in range(args.loops)
                                           for l in base[s:e]] + base[e:]

    def seq(n):
        if n in unshared:
            return unshared[n]
        if second:
            return base[:s] + base[s:e] + (second if n == 2 else []) + base[e:]
        return base[:s] + base[s:e] * n + base[e:]

    def passes(n):
        return len(seq(n))

    base_types = getattr(model.config, "layer_types", None)

    def set_depth(n):
        model.model.layers = nn.ModuleList(seq(n))
        model.config.num_hidden_layers = len(seq(n))
        # Qwen3-style models index per-layer attention types by position, so the
        # repeated block needs its types repeated too or the forward runs out.
        if base_types:
            model.config.layer_types = (list(base_types[:s])
                                        + list(base_types[s:e]) * n
                                        + list(base_types[e:]))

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
    if args.variant not in ("control", "mid_zero"):
        for i, layer in enumerate(base[s:e]):
            handles.append(layer.register_forward_hook(make_hook(i)))

    depth_choices = ([int(x) for x in args.loops_random.split(",")]
                     if args.loops_random else [])
    set_depth(1 if args.variant == "control" else (depth_choices[0] if depth_choices
                                                   else args.loops))

    other = [p for p in model.parameters() if p.requires_grad]
    param_groups = [{"params": other, "lr": args.lr, "weight_decay": 0.01}]
    if gated:
        param_groups.append({"params": list(gates.parameters()),
                             "lr": args.lr * args.gate_lr_mult,
                             "weight_decay": 0.0})
    if len(zero_gates):
        param_groups.append({"params": list(zero_gates),
                             "lr": args.lr * args.gate_lr_mult,
                             "weight_decay": 0.0})
    if args.optim == "adafactor":
        from transformers.optimization import Adafactor
        opt = Adafactor(param_groups, lr=args.lr,
                        scale_parameter=False, relative_step=False,
                        warmup_init=False, weight_decay=0.01)
        opt.clip_threshold = 1.0
    else:
        opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    sched = None
    if args.sched == "cosine":
        def lr_lambda(st):
            if st < args.warmup:
                return (st + 1) / args.warmup
            p = (st - args.warmup) / max(1, args.steps - args.warmup)
            return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (
                1 + math.cos(math.pi * p))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # the tokenizer differs per model, so it has to be part of the cache key; so
    # does the directory, because two corpora both have a file called "valid"
    # (a run on the mixed corpus once scored itself on TinyStories)
    mtag = os.path.basename(os.path.normpath(args.model))

    def key(path):
        p = os.path.normpath(path)
        return f"{mtag}_{os.path.basename(os.path.dirname(p))}_{os.path.splitext(os.path.basename(p))[0]}"
    stem, vstem = key(args.train), key(args.valid)
    # one cache per corpus, not per --out: arms started together would each
    # tokenise the same file and race on the same cache path
    cdir = os.environ.get("LOOPGATE_CACHE") or os.path.join(
        os.path.dirname(os.path.normpath(args.out)), "cache")
    os.makedirs(cdir, exist_ok=True)
    train_ids = load_blocks(args.train, tok, args.block, limit=args.max_train_blocks,
                            cache=args.train_cache or os.path.join(cdir, f"cache_{stem}_{args.block}.pt"))
    valid_ids = load_blocks(args.valid, tok, args.block, limit=args.eval_blocks,
                            cache=args.valid_cache or os.path.join(cdir, f"cache_{vstem}_{args.block}.pt"))
    cur = 1 if args.variant == "control" else args.loops
    print(f"[{args.tag}] layers={nlayers} middle={s}:{e} loops={args.loops} "
          f"passes={passes(cur)} (+{100*(passes(cur)/nlayers-1):.0f}%) "
          f"gates={'off' if not gated else args.variant}", flush=True)

    @torch.no_grad()
    def evaluate():
        model.eval()
        out = {}
        if args.eval_depths == 0:        # the depth this run trains at
            ns = [1 if args.variant == "control" else args.loops]
        elif args.eval_depths == 1:
            ns = [1]
        else:
            ns = [1, 2, 3]
        for n in ns:
            set_depth(n)
            per = []
            for i in range(0, len(valid_ids), args.eval_bs):
                b = valid_ids[i:i + args.eval_bs].to(dev)
                # score the model that will be exported: with --amp the forward runs
                # in bfloat16, exactly as it did in training. In float32 the master
                # weights read about 0.05 better or worse than the bfloat16 model
                # after a few steps at lr 1e-5, because each step moves a weight by
                # less than one bfloat16 step.
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                    logits = model(b).logits
                per += F.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.size(-1)),
                    b[:, 1:].reshape(-1), reduction="none"
                ).view(b.size(0), -1).mean(1).tolist()
            out[n] = per                 # per-block, for paired comparisons
        set_depth(1 if args.variant == "control" else args.loops)
        model.train()
        return out

    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, f"{args.tag}.jsonl"), "w")

    def log(obj):
        logf.write(json.dumps(obj) + "\n")
        logf.flush()

    log({"config": vars(args), "passes": passes(args.loops)})

    def export(step):
        """write the stack as a plain HF checkpoint in bfloat16, so any engine can
        load it. The second pass's gates are folded into the rows of its output
        projections, which is what multiplying a residual branch by a vector is."""
        cfg = copy.deepcopy(model.config)
        cfg.num_hidden_layers = len(model.model.layers)
        sd = {k: v.detach().to("cpu", torch.bfloat16).clone() for k, v in model.state_dict().items()}
        k = e - s
        with torch.no_grad():
            for j in range(len(second)):
                for name, g in ((f"model.layers.{s + k + j}.self_attn.o_proj.weight", zero_gates[2 * j]),
                                (f"model.layers.{s + k + j}.mlp.down_proj.weight", zero_gates[2 * j + 1])):
                    sd[name].mul_(g.detach().to("cpu", torch.bfloat16)[:, None])
        out = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
        missing, unexpected = out.load_state_dict(sd, strict=False)
        assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing[:5], unexpected[:5])
        path = os.path.join(args.export_dir, f"{args.tag}_s{step}")
        out.save_pretrained(path)
        tok.save_pretrained(path)
        del out, sd
        print(f"  exported {path}", flush=True)

    # the loss before any training, logged like the others: for a loop this is
    # what inserting it costs, and for mid_zero it is the dense model's own loss
    ev = evaluate()
    rec0 = {"step": 0, "loss": None, "min": 0.0,
            "val": {f"n{k}": round(sum(v) / len(v), 4) for k, v in ev.items()},
            "blocks": {f"n{k}": [round(x, 4) for x in v] for k, v in ev.items()}}
    log(rec0)
    print(f"  step     0 val " + " ".join(f"n={k} {sum(v) / len(v):.4f}" for k, v in ev.items()), flush=True)

    t0 = time.time()
    run = 0.0
    gen = torch.Generator().manual_seed(args.seed)
    depth_choices = ([int(x) for x in args.loops_random.split(",")]
                     if args.loops_random else [])
    order, cursor = torch.randperm(len(train_ids), generator=gen), 0
    export_at = {int(x) for x in args.export_at.split(",") if x}
    for step in range(1, args.steps + 1):
        if depth_choices and args.variant != "control":
            set_depth(depth_choices[torch.randint(len(depth_choices), (1,),
                                                  generator=gen).item()])
        total_loss = 0.0
        for _ in range(args.accum):
            if args.sequential:
                if cursor + args.bs > len(train_ids):
                    order, cursor = torch.randperm(len(train_ids), generator=gen), 0
                idx = order[cursor:cursor + args.bs]
                cursor += args.bs
            else:
                idx = torch.randint(0, len(train_ids), (args.bs,), generator=gen)
            b = train_ids[idx].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                logits = model(b).logits
                loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                       b[:, 1:].reshape(-1))
            (loss / args.accum).backward()
            total_loss += loss.item()
            del loss, logits, b   # free the graph before the next accumulation
        if args.optim == "adafactor":
            opt.step()
        else:
            torch.nn.utils.clip_grad_norm_(
                [p for g in param_groups for p in g["params"]], 1.0)
            opt.step()
        if sched is not None:
            sched.step()
        opt.zero_grad(set_to_none=True)
        run += total_loss / args.accum
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate()
            rec = {"step": step, "loss": run / args.eval_every,
                   "min": round((time.time() - t0) / 60, 2),
                   "val": {f"n{k}": round(sum(v) / len(v), 4) for k, v in ev.items()},
                   "blocks": {f"n{k}": [round(x, 4) for x in v] for k, v in ev.items()}}
            if gated:
                REC["stats"] = {}
                REC["on"] = True
                with torch.no_grad():
                    model(valid_ids[:8].to(dev))
                REC["on"] = False
                gv = list(REC["stats"].values())
                rec["gate"] = {"min": round(min(gv), 4), "max": round(max(gv), 4)}
            if len(zero_gates):
                gs = [g.detach().float() for g in zero_gates]
                rec["gate"] = {"min": round(min(g.abs().mean().item() for g in gs), 5),
                               "max": round(max(g.abs().mean().item() for g in gs), 5)}
                rec["zero_gates"] = [
                    {"layer": j // 2, "branch": "attn" if j % 2 == 0 else "mlp",
                     "mean_abs": round(gs[j].abs().mean().item(), 5),
                     "frac_moved": round((gs[j].abs() > 0.01).float().mean().item(), 4),
                     "mean": round(gs[j].mean().item(), 5)}
                    for j in range(len(gs))]
            run = 0.0
            log(rec)
            evs = " ".join(f"n={k} {sum(v) / len(v):.4f}" for k, v in ev.items())
            gates_s = f" gates {rec['gate']['min']:.4f}-{rec['gate']['max']:.4f}" if "gate" in rec else ""
            print(f"  step {step:5d} train {rec['loss']:.4f} {evs}{gates_s} "
                  f"{rec['min']}min", flush=True)
        if step in export_at:
            export(step)

    if args.save_final:
        if not args.unshare:
            set_depth(1)   # store the base layout (see scripts/canonicalize.py)
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save({"state": sd, "config": vars(args),
                    "loop_start": args.loop_start, "loop_end": args.loop_end,
                    "loops": args.loops, "variant": args.variant}, args.save_final)
        print(f"saved {args.save_final}", flush=True)
    for h in handles:
        h.remove()
    logf.close()
    print(f"[{args.tag}] done")


if __name__ == "__main__":
    main()
