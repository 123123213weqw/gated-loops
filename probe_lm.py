"""What does each pass of a repeated block contribute in a fine-tuned LM?

Loads a checkpoint saved in base layout (retrofit2.py --save_final), then for
L = 1, 2, 3, 4 passes of the block measures the validation loss, and for L = 3
the size of every layer's update at the last token.

    python3 probe_lm.py runs/probe_lm/p_front.pt --lo 2 --hi 6
"""

import argparse

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import retrofit2 as R


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--model", default="/data/wangyue/models/SmolLM2-1.7B")
    ap.add_argument("--lo", type=int, required=True)
    ap.add_argument("--hi", type=int, required=True)
    ap.add_argument("--valid", default="/data/wangyue/datasets/tinystories/valid.txt")
    ap.add_argument("--blocks", type=int, default=64)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state"], strict=True)        # base layout
    model.cuda().eval()
    base = list(model.model.layers)
    types = list(getattr(model.config, "layer_types", []) or [])
    ids = R.load_blocks(args.valid, tok, 512, limit=args.blocks,
                        cache=args.ckpt.rsplit("/", 1)[0] + "/cache_valid_512.pt").cuda()

    def install(loops):
        idx = (list(range(args.lo)) + list(range(args.lo, args.hi)) * loops
               + list(range(args.hi, len(base))))
        model.model.layers = torch.nn.ModuleList([base[i] for i in idx])
        model.config.num_hidden_layers = len(idx)
        if types:
            model.config.layer_types = [types[i] for i in idx]

    def loss():
        tot = n = 0.0
        for i in range(0, len(ids), 4):
            b = ids[i:i + 4]
            lg = model(b, use_cache=False).logits
            tot += F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.size(-1)),
                                   b[:, 1:].reshape(-1), reduction="sum").item()
            n += b.numel() - b.size(0)
        return tot / n

    lo, hi, n = args.lo, args.hi, len(base)
    label = lambda k: ("pre" if k < lo else "mid" if k < hi else "post")  # noqa: E731
    print(f"block = layers {lo}:{hi - 1} of {n}; validation loss on {args.blocks} blocks")
    for L in (1, 2, 3, 4):
        install(L)
        print(f"  {L} pass(es) of the block ({n + (hi - lo) * (L - 1)} layer passes): loss {loss():.4f}")

    # update size per layer with 3 passes. A shared module is called once per
    # pass, in stack order, so each call consumes the next position it occupies;
    # the hook is registered once per distinct module.
    from collections import defaultdict, deque

    install(3)
    seq = list(range(lo)) + list(range(lo, hi)) * 3 + list(range(hi, n))
    positions = defaultdict(list)
    for pos, layer in enumerate(model.model.layers):
        positions[id(layer)].append(pos)
    pending = {i: deque(p) for i, p in positions.items()}
    seen, handles = {}, []

    def hook(mod, inp, out):
        x, y = inp[0], (out[0] if isinstance(out, tuple) else out)
        rel = ((y - x).norm(dim=-1) / (x.norm(dim=-1) + 1e-6)).mean()
        seen[pending[id(mod)].popleft()] = float(rel)

    done = set()
    for layer in model.model.layers:
        if id(layer) not in done:
            handles.append(layer.register_forward_hook(hook))
            done.add(id(layer))
    model(ids[:8], use_cache=False)
    for h_ in handles:
        h_.remove()

    per = hi - lo
    by = defaultdict(list)
    for pos in range(len(seq)):
        grp = "pre" if pos < lo else ("mid" if pos < lo + 3 * per else "post")
        by[grp].append(seen.get(pos, float("nan")))
    print("  relative update per layer with 3 passes (mean over tokens):")
    for grp in ("pre", "mid", "post"):
        print(f"    {grp:4s}: " + " ".join(f"{v:.3f}" for v in by[grp]))
    mid = by["mid"]
    print("  mean update of one block layer in pass 1 / 2 / 3: "
          + " / ".join(f"{sum(mid[i * per:(i + 1) * per]) / per:.3f}" for i in range(3))
          + f"   | mean of the {n - hi} layers after the block: "
          f"{sum(by['post']) / len(by['post']):.3f}")


if __name__ == "__main__":
    main()
