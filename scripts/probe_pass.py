"""What is the second pass worth to a checkpoint that trained with it?

The zero-gated loop of section 16 folds its gates into the exported
checkpoint's weights: the file holds a 32-layer stack in which layers s+k to
s+2k are the second pass, k of them after the k first-pass layers. This scores
that stack on the validation blocks as it is, and again with the second pass
taken out. The difference is what the pass is worth to the trained model, to
be read against the loop's lead over its control.

    python3 scripts/probe_pass.py --model RUNS/rep_l40/ckpt/l_17_21_s1_s12207 --s 17 --k 4
"""

import argparse
import copy
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

sys.path.insert(0, ".")
import retrofit2 as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="an exported looped checkpoint, a plain file")
ap.add_argument("--s", type=int, required=True, help="where the looped block starts in the base model")
ap.add_argument("--k", type=int, default=4, help="layers in the looped block; 0 scores a plain model")
ap.add_argument("--cache", default="/data/wangyue/runs/cache/cache_mix_valid_512.pt")
ap.add_argument("--blocks", type=int, default=256)
ap.add_argument("--eval_bs", type=int, default=4)
args = ap.parse_args()

dev = "cuda"
obj = torch.load(args.cache)
ids = (obj["ids"] if isinstance(obj, dict) else obj)[:args.blocks].to(dev)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(dev).eval()
full = list(model.model.layers)
assert len(full) == model.config.num_hidden_layers, "expected the expanded stack"
second = full[args.s + args.k: args.s + 2 * args.k] if args.k else []
assert len(second) == args.k, "the stack is too short to hold two passes of the block"


def score(layers, label):
    model.model.layers = torch.nn.ModuleList(layers)
    model.config.num_hidden_layers = len(layers)
    t = getattr(model.config, "layer_types", None)
    if t:
        model.config.layer_types = list(t[:len(layers)]) if len(layers) == len(full) else (
            list(t[:args.s + args.k]) + list(t[args.s + 2 * args.k:]))
    for i, layer in enumerate(layers):
        # the cache is indexed by this, and the coda still carries its old numbers
        layer.self_attn.layer_idx = i
    per = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(ids), args.eval_bs):
            b = ids[i:i + args.eval_bs]
            logits = model(b).logits
            per += F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                                   b[:, 1:].reshape(-1), reduction="none").view(b.size(0), -1).mean(1).tolist()
    print(f"{label:22s} {len(layers)} layers  loss {sum(per) / len(per):.4f}", flush=True)
    return per


t0 = time.time()
if not args.k:
    score(full, "plain model")
    sys.exit(0)
# the second pass follows the first: layers s .. s+k are the block, s+k .. s+2k its gated copy
a = score(full, "with the second pass")
b = score(full[:args.s + args.k] + full[args.s + 2 * args.k:], "without it")
d = [x - y for x, y in zip(b, a)]
rng = torch.Generator().manual_seed(0)
boots = sorted(sum(d[torch.randint(0, len(d), (1,), generator=rng).item()] for _ in range(len(d))) / len(d)
               for _ in range(4000))
print(f"removing the pass costs {sum(d) / len(d):+.4f} [{boots[100]:+.4f}, {boots[3900]:+.4f}] nats "
      f"({time.time() - t0:.0f}s)", flush=True)
