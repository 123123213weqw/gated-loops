"""Does a longer sequence per step buy throughput at the same token count?

The current recipe reads 512-token blocks, batch 8, so every step is 4096
tokens through 32 passes. Longer sequences reuse each layer's weights over more
activations and need fewer kernel launches, at the cost of memory. Same tokens
per step in each row: 512 x 8, 1024 x 4, 2048 x 2.

    python3 scripts/bench_seq.py --steps 10
"""

import argparse
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

sys.path.insert(0, "/data/wangyue/code/loopgate")

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/data/wangyue/models/loopgate_qwen3-1.7b")
ap.add_argument("--steps", type=int, default=10)
ap.add_argument("--warmup", type=int, default=3)
ap.add_argument("--s", type=int, default=2)
ap.add_argument("--e", type=int, default=6)
args = ap.parse_args()

obj = torch.load("/data/wangyue/runs/cache/cache_mix_train_512.pt", mmap=True)
ids = (obj["ids"] if isinstance(obj, dict) else obj).reshape(-1)
dev = "cuda"


def build():
    m = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(dev)
    base = list(m.model.layers)
    m.model.layers = torch.nn.ModuleList(base[:args.s] + base[args.s:args.e] * 2 + base[args.e:])
    m.config.num_hidden_layers = len(m.model.layers)
    t = getattr(m.config, "layer_types", None)
    if t:
        m.config.layer_types = list(t[:args.s]) + list(t[args.s:args.e]) * 2 + list(t[args.e:])
    m.gradient_checkpointing_enable()
    m.enable_input_require_grads()
    return m


def run(block, bs, weights):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m = build()
    if weights == "bfloat16":
        m = m.to(torch.bfloat16)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-5, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    g = torch.Generator().manual_seed(0)
    start = torch.randperm(len(ids) // block, generator=g) * block
    m.train()
    t0 = None
    try:
        for step in range(1, args.steps + 1):
            b = ids[start[step - 1]:start[step - 1] + block].reshape(1, block).repeat(bs, 1).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=weights != "bfloat16"):
                lg = m(b).logits
                loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.size(-1)), b[:, 1:].reshape(-1))
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step == args.warmup:
                torch.cuda.synchronize(); t0 = time.time()
            elif step == args.steps:
                torch.cuda.synchronize()
        secs = time.time() - t0
        n = (args.steps - args.warmup) * bs * block
        print(f"{block:5d} x {bs:2d}  {weights:9s}  {n / secs:8.0f} tok/s  "
              f"{1000 * secs / (args.steps - args.warmup):6.0f} ms/step  "
              f"peak {torch.cuda.max_memory_allocated() / 1e9:5.1f} GB", flush=True)
    except torch.OutOfMemoryError:
        print(f"{block:5d} x {bs:2d}  {weights:9s}  does not fit", flush=True)
        torch.cuda.empty_cache()
    del m, opt
    torch.cuda.empty_cache()


for block, bs in ((512, 8), (1024, 4), (2048, 2), (1024, 8), (2048, 4)):
    run(block, bs, "float32")
run(1024, 8, "bfloat16")
