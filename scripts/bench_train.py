"""How fast can this machine train the 1.7B model, by configuration?

The current setup is float32 weights with AdamW, bfloat16 autocast and gradient
checkpointing: 1.15 s per step of 8 x 512 tokens, about 3,500 tokens a second
on an L40 whose bfloat16 peak is far above what that implies. This measures
tokens a second and peak memory for the alternatives, one looped block of four
layers run twice, so the numbers compare with the runs in run37.

    python3 scripts/bench_train.py --steps 15
"""

import argparse
import copy
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

sys.path.insert(0, "/data/wangyue/code/loopgate")
import retrofit2 as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/data/wangyue/models/loopgate_qwen3-1.7b")
ap.add_argument("--steps", type=int, default=12)
ap.add_argument("--warmup", type=int, default=3)
ap.add_argument("--s", type=int, default=2)
ap.add_argument("--e", type=int, default=6)
ap.add_argument("--compile", action="store_true", help="also try torch.compile on the best plain config")
ap.add_argument("--blocks", type=int, default=512)
ap.add_argument("--only", default="", help="comma list of config names to run")
ap.add_argument("--gates", action="store_true", help="run the gate hook configurations too")
args = ap.parse_args()

obj = torch.load("/data/wangyue/runs/cache/cache_mix_train_512.pt", mmap=True)
train = (obj["ids"] if isinstance(obj, dict) else obj)[:4096]
dev = "cuda"


def add_gates(m, cast):
    """the second copy behind a zero gate, as retrofit2 --variant mid_zero does"""
    base = list(m.model.layers)
    s, e = args.s, args.e
    second = []
    for l in base[s:e]:
        cp = copy.deepcopy(l)
        orig = dict(l.named_parameters())
        for name in list(dict(cp.named_parameters())):
            mod, parts = cp, name.split(".")
            for q in parts[:-1]:
                mod = getattr(mod, q)
            setattr(mod, parts[-1], orig[name])
        second.append(cp)
    gs = [torch.nn.Parameter(torch.zeros(m.config.hidden_size, device="cuda")) for _ in range(2 * len(second))]
    def hook(g):
        def fn(mod, inp, out):
            d = out[0].dtype if isinstance(out, tuple) else out.dtype
            gg = g.to(d) if cast else g
            return (out[0] * gg,) + tuple(out[1:]) if isinstance(out, tuple) else out * gg
        return fn
    for j, cp in enumerate(second):
        cp.self_attn.register_forward_hook(hook(gs[2 * j]))
        cp.mlp.register_forward_hook(hook(gs[2 * j + 1]))
    m.model.layers = torch.nn.ModuleList(base[:s] + base[s:e] + second + base[e:])
    m.config.num_hidden_layers = len(m.model.layers)
    t = getattr(m.config, "layer_types", None)
    if t:
        m.config.layer_types = list(t[:s]) + list(t[s:e]) * 2 + list(t[e:])
    return m, gs


def build(weights, loops=2):
    m = AutoModelForCausalLM.from_pretrained(args.model, dtype=weights).to(dev)
    base = list(m.model.layers)
    m.model.layers = torch.nn.ModuleList(base[:args.s] + base[args.s:args.e] * loops + base[args.e:])
    m.config.num_hidden_layers = len(m.model.layers)
    t = getattr(m.config, "layer_types", None)
    if t:
        m.config.layer_types = list(t[:args.s]) + list(t[args.s:args.e]) * loops + list(t[args.e:])
    return m


def run(name, weights, optim, ckpt, bs, accumulate=1, compile_=False, gate=None):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m = build(weights)
    extra = []
    if gate is not None:
        m, extra = add_gates(m, cast=gate)
    if ckpt:
        m.gradient_checkpointing_enable()
        m.enable_input_require_grads()
    params = list(m.parameters()) + extra
    if optim == "adamw":
        opt = torch.optim.AdamW(params, lr=1e-5, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    else:
        from transformers.optimization import Adafactor
        opt = Adafactor(params, lr=1e-5, scale_parameter=False, relative_step=False,
                        warmup_init=False, weight_decay=0.01)
    target = m
    if compile_:
        target = torch.compile(m, mode="default")
    g = torch.Generator().manual_seed(0)
    order = torch.randperm(train.size(0), generator=g)
    m.train()
    t0 = None
    for step in range(1, args.steps + 1):
        i = (step - 1) * bs
        b = train[order[i:i + bs]].to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=weights != torch.bfloat16):
            lg = target(b).logits
            loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.size(-1)), b[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step == args.warmup:
            torch.cuda.synchronize()
            t0 = time.time()
        elif step > args.warmup:
            torch.cuda.synchronize()
    dt = time.time() - t0
    n = (args.steps - args.warmup) * bs * 512
    print(f"{name:44s} {n / dt:8.0f} tok/s  {1000 * dt / (args.steps - args.warmup):6.0f} ms/step  "
          f"peak {torch.cuda.max_memory_allocated() / 1e9:5.1f} GB", flush=True)
    del m, opt, target
    torch.cuda.empty_cache()


CFGS = [
    ("current: fp32 weights, AdamW, ckpt, bs 8", torch.float32, "adamw", True, 8, False),
    ("fp32 weights, Adafactor, ckpt, bs 16", torch.float32, "adafactor", True, 16, False),
    ("fp32 weights, Adafactor, ckpt, bs 32", torch.float32, "adafactor", True, 32, False),
    ("bf16 weights, Adafactor, ckpt, bs 16", torch.bfloat16, "adafactor", True, 16, False),
    ("bf16 weights, Adafactor, ckpt, bs 32", torch.bfloat16, "adafactor", True, 32, False),
    ("fp32 weights, Adafactor, no ckpt, bs 4", torch.float32, "adafactor", False, 4, False),
    ("bf16 weights, Adafactor, no ckpt, bs 8", torch.bfloat16, "adafactor", False, 8, False),
]
if args.compile:
    CFGS.append(("bf16 weights, Adafactor, ckpt, bs 16, compile", torch.bfloat16, "adafactor", True, 16, True))
CFGS = [
    # what the runs do now, and the same with torch.compile, to see whether the
    # compiler can fuse across the gate hooks
    ("fp32, AdamW, ckpt, bs 8, zero gate (what runs now)", torch.float32, "adamw", True, 8, False, False),
    ("fp32, AdamW, ckpt, bs 8, zero gate, compile", torch.float32, "adamw", True, 8, True, False),
    ("fp32, AdamW, no ckpt, bs 4, zero gate, compile", torch.float32, "adamw", False, 4, True, False),
]
for name, w, o, c, b, cp, ga in CFGS:
    try:
        run(name, w, o, c, b, compile_=cp, gate=ga)
    except torch.OutOfMemoryError:
        print(f"{name:44s} does not fit", flush=True)
        torch.cuda.empty_cache()
