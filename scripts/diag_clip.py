"""Is the loop arm's gradient clipped harder than the control's?

retrofit2.py clips the gradient of every trainable parameter to a total norm
of 1. In a mid_zero arm that total includes the eight gate vectors, whose
gradient does not pass through the gate itself. If the gates' share of the norm
is large, the base weights' gradient is scaled down by a different, and more
variable, factor in the loop arm than in the control; under AdamW a fluctuating
factor is not cancelled, so the base weights would take smaller effective steps
there. This measures the shares on real batches.

    python3 scripts/diag_clip.py --gate zero       # the looped model at step 0
    python3 scripts/diag_clip.py --gate trained    # gates held at 0.015
    python3 scripts/diag_clip.py --loops 1         # the control
"""

import argparse
import copy

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/data/wangyue/models/loopgate_qwen3-1.7b")
ap.add_argument("--loops", type=int, default=2)
ap.add_argument("--s", type=int, default=17)
ap.add_argument("--e", type=int, default=21)
ap.add_argument("--gate", default="zero", help="zero: gates at 0; trained: held at 0.015")
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--batches", type=int, default=8)
ap.add_argument("--cache", default="/data/wangyue/runs/cache/cache_mix_train_512.pt")
args = ap.parse_args()

dev = "cuda"
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(dev)
base = list(model.model.layers)
k = args.e - args.s
gates = []


def tied_copy(layer):
    """as retrofit2.tied_copy: a second module object over the same parameters"""
    cp = copy.deepcopy(layer)
    orig = dict(layer.named_parameters())
    for name in list(dict(cp.named_parameters())):
        mod, parts = cp, name.split(".")
        for q in parts[:-1]:
            mod = getattr(mod, q)
        setattr(mod, parts[-1], orig[name])
    return cp


def hook(g):
    def fn(mod, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        new = o * g
        return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
    return fn


second = []
if args.loops == 2:
    for j in range(k):
        cp = tied_copy(base[args.s + j])
        second.append(cp)
        for branch in (cp.self_attn, cp.mlp):
            g = torch.nn.Parameter(torch.full((model.config.hidden_size,),
                                              0.0 if args.gate == "zero" else 0.015, device=dev))
            gates.append(g)
            branch.register_forward_hook(hook(g))
layers = base[:args.s] + base[args.s:args.e] + second + base[args.e:]
model.model.layers = torch.nn.ModuleList(layers)
model.config.num_hidden_layers = len(layers)
t = getattr(model.config, "layer_types", None)
if t:
    model.config.layer_types = (list(t[:args.s]) + list(t[args.s:args.e]) * args.loops
                                + list(t[args.e:]))
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model.train()

obj = torch.load(args.cache, mmap=True)
ids_all = obj["ids"] if isinstance(obj, dict) else obj
gen = torch.Generator().manual_seed(1)
rows = []
for b in range(args.batches):
    idx = torch.randint(0, ids_all.size(0), (args.bs,), generator=gen)
    x = ids_all[idx].to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x).logits
        loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))
    model.zero_grad(set_to_none=True)
    loss.backward()
    seen, tot = set(), 0.0
    for p in model.parameters():
        if p.grad is None or id(p) in seen:
            continue
        seen.add(id(p))
        tot += float((p.grad.float() ** 2).sum())
    gate_norm = float(torch.sqrt(sum((g.grad.float() ** 2).sum() for g in gates))) if gates else 0.0
    total = tot ** 0.5 + 0.0
    rows.append((loss.item(), total, gate_norm))
    print(f"batch {b}: loss {loss.item():.4f}  base grad norm {total:.3f}  gate grad norm {gate_norm:.3f}",
          flush=True)
n = len(rows)
clip = sum(min(1.0, 1.0 / (r[1] ** 2 + r[2] ** 2) ** 0.5) for r in rows) / n
print(f"mean over {n} batches: base norm {sum(r[1] for r in rows) / n:.3f}, "
      f"gate norm {sum(r[2] for r in rows) / n:.3f}, clip factor applied {clip:.3f}", flush=True)
