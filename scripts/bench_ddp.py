"""Does data-parallel across two cards pay?

Same model and the same 32-pass loop stack as the runs, random token ids (the
question is throughput, not learning), batch 8 per card. Run once with one card
and once with two:

    python bench_ddp.py --steps 12
    torchrun --nproc_per_node=2 bench_ddp.py --steps 12

Tokens a second counts both cards, so a perfect scaling doubles the number.
"""

import argparse
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/data/wangyue/models/loopgate_qwen3-1.7b")
ap.add_argument("--steps", type=int, default=12)
ap.add_argument("--warmup", type=int, default=3)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--block", type=int, default=512)
ap.add_argument("--loops", type=int, default=2)
ap.add_argument("--s", type=int, default=2)
ap.add_argument("--e", type=int, default=6)
ap.add_argument("--weights", default="float32", choices=["float32", "bfloat16"])
args = ap.parse_args()

world = int(os.environ.get("WORLD_SIZE", "1"))
rank = int(os.environ.get("RANK", "0"))
local = int(os.environ.get("LOCAL_RANK", "0"))
torch.cuda.set_device(local)
dev = f"cuda:{local}"
if world > 1:
    dist.init_process_group("nccl")
torch.manual_seed(0)

dt = torch.float32 if args.weights == "float32" else torch.bfloat16
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(dev)
base = list(model.model.layers)
model.model.layers = torch.nn.ModuleList(base[:args.s] + base[args.s:args.e] * args.loops + base[args.e:])
model.config.num_hidden_layers = len(model.model.layers)
t = getattr(model.config, "layer_types", None)
if t:
    model.config.layer_types = list(t[:args.s]) + list(t[args.s:args.e]) * args.loops + list(t[args.e:])
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
raw = model
if world > 1:
    model = torch.nn.parallel.DistributedDataParallel(raw, device_ids=[local])
params = list(raw.parameters())
from transformers.optimization import Adafactor  # noqa: E402

opt = Adafactor(params, lr=1e-5, scale_parameter=False, relative_step=False,
                warmup_init=False, weight_decay=0.01)
gen = torch.Generator().manual_seed(1000 + rank)
data = torch.randint(0, 151936, (args.steps * args.bs, args.block), generator=gen)
model.train()
t0 = None
for step in range(1, args.steps + 1):
    b = data[(step - 1) * args.bs: step * args.bs].to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dt != torch.bfloat16):
        lg = model(b).logits
        loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.size(-1)), b[:, 1:].reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    if step == args.warmup:
        torch.cuda.synchronize()
        t0 = time.time()
    elif step > args.warmup and step == args.steps:
        torch.cuda.synchronize()
secs = time.time() - t0
n = (args.steps - args.warmup) * args.bs * args.block * world
if rank == 0:
    print(f"{world} card(s), {args.weights}, bs {args.bs} each: {n / secs:8.0f} tok/s "
          f"({1000 * secs / (args.steps - args.warmup):6.0f} ms/step) "
          f"peak {torch.cuda.max_memory_allocated() / 1e9:5.1f} GB", flush=True)
if world > 1:
    dist.destroy_process_group()
