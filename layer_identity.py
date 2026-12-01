"""Do the layers of a pretrained LM do different things from each other?

Removing one middle layer barely hurts; that only shows the layer is not
load-bearing on its own. To tell "interchangeable" from "specialised but
redundant", each test asks a different question. All are inference only.

  ablate i            drop layer i
  twin-next i         put a second copy of layer i+1 where layer i was
  twin-far i          put a copy of layer i+8 where layer i was
  swap i,i+1          exchange two neighbours
  shuffle a:b         random order for layers a..b
  reverse a:b         run layers a..b backwards
  move a:b -> k       cut the block and insert it elsewhere
  drop k              remove several middle layers at once
  dup i               run layer i twice in a row (this is what a loop does)
  dup a:b             run the block twice
  append a:b          run the block again at the end

If "twin" costs about what "ablate" costs, the layer's own weights matter. If
it costs about nothing, any layer will do in that slot. Section [5] is the one
that speaks to looping: it is the initial cost of the operation a loop performs,
before any fine-tuning.

    python3 layer_identity.py --model /data/wangyue/models/SmolLM2-1.7B [--only 5]
"""

import argparse
import random

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def boot(d, n=3000):
    rng = random.Random(0)
    N = len(d)
    means = sorted(sum(d[rng.randrange(N)] for _ in range(N)) / N for _ in range(n))
    return sum(d) / N, means[int(0.025 * n)], means[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--valid", default="/data/wangyue/datasets/tinystories/valid.txt")
    ap.add_argument("--blocks", type=int, default=128)
    ap.add_argument("--label", default="")
    ap.add_argument("--only", type=int, nargs="*", default=None,
                    help="run only these sections, e.g. --only 5")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model.cuda().eval()
    base = list(model.model.layers)
    n = len(base)
    types = list(getattr(model.config, "layer_types", []) or [])
    import sys
    sys.path.insert(0, "/data/wangyue/code/loopgate")
    import retrofit2 as R
    tag = args.label or args.model.rstrip("/").split("/")[-1]
    ids = R.load_blocks(args.valid, tok, 512, limit=args.blocks,
                        cache=f"/data/wangyue/runs/probe_lm/cache_{tag}_valid_512.pt").cuda()

    def sec(k):
        return args.only is None or k in args.only

    @torch.no_grad()
    def blocks_loss(order):
        model.model.layers = torch.nn.ModuleList([base[i] for i in order])
        model.config.num_hidden_layers = len(order)
        if types:
            model.config.layer_types = [types[i] for i in order]
        out = []
        for i in range(0, len(ids), 4):
            b = ids[i:i + 4]
            lg = model(b, use_cache=False).logits
            out += F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.size(-1)),
                                   b[:, 1:].reshape(-1), reduction="none"
                                   ).view(b.size(0), -1).mean(1).tolist()
        return out

    ident = list(range(n))
    b0 = blocks_loss(ident)
    base_loss = sum(b0) / len(b0)
    print(f"{tag}: {n} layers, {len(ids)} validation blocks, baseline loss {base_loss:.4f}", flush=True)
    sd = (sum((x - base_loss) ** 2 for x in b0) / (len(b0) - 1)) ** 0.5
    print(f"per-block sd {sd:.3f}, so an unpaired standard error would be {sd / len(b0) ** 0.5:.4f};"
          " the CIs below are paired over blocks", flush=True)

    def show(name, order):
        m, lo, hi = boot([x - y for x, y in zip(blocks_loss(order), b0)])
        flag = "" if lo * hi > 0 else "   (CI includes 0)"
        print(f"  {name:34s} {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]{flag}", flush=True)
        return m

    if sec(1):
        print("\n[1] ablate one layer")
        for i in range(n):
            show(f"ablate {i}", [k for k in ident if k != i])

    if sec(2):
        print("\n[2] replace a layer by a copy of another (is its own weight needed?)")
        for i in range(3, min(n - 2, 19)):
            show(f"twin-next: {i} <- copy of {i + 1}", [i + 1 if k == i else k for k in ident])
        for i in range(3, min(n - 8, 15)):
            show(f"twin-far: {i} <- copy of {i + 8}", [i + 8 if k == i else k for k in ident])
        # the same distance, the other direction: earlier weights moved later.
        # if the move tests are telling the truth this should be much cheaper
        # than twin-far, which moves later weights earlier.
        for i in range(11, min(n - 1, 23)):
            show(f"twin-back: {i} <- copy of {i - 8}", [i - 8 if k == i else k for k in ident])

    if sec(3):
        print("\n[3] reorder")
        for i in (3, 7, 11, 15, 19):
            if i + 1 < n:
                o = list(ident)
                o[i], o[i + 1] = o[i + 1], o[i]
                show(f"swap {i},{i + 1}", o)
        mid = list(range(6, 18))
        for s in range(3):
            p = mid[:]
            random.Random(s).shuffle(p)
            show(f"shuffle 6:17 (seed {s})", list(range(6)) + p + list(range(18, n)))
        show("reverse 6:17", list(range(6)) + mid[::-1] + list(range(18, n)))
        blk = list(range(2, 6))
        rest = [k for k in ident if k not in blk]
        show("move 2:5 to after 12", rest[:11] + blk + rest[11:])
        blk = list(range(10, 14))
        rest = [k for k in ident if k not in blk]
        show("move 10:13 to position 2", rest[:2] + blk + rest[2:])
        for i, j in ((5, 15), (11, 3), (16, 6), (20, 10)):
            if i < n and j < n:
                rest = [k for k in ident if k != i]
                show(f"move {i} to position {j}", rest[:j] + [i] + rest[j:])

    if sec(4):
        print("\n[4] remove several middle layers at once")
        for ks in ([10, 14], [8, 12, 16], [6, 9, 12, 15, 18], [4, 7, 10, 13, 16, 19]):
            show(f"drop {ks}", [k for k in ident if k not in ks])

    if sec(5):
        # The loop operation itself: run a layer again, keeping the original.
        # This is the cost a looped fine-tune has to start from.
        print("\n[5] run a layer twice (the atom of a loop)")
        # every layer, because the whole argument of this section rests on
        # which ones are expensive to run twice
        for i in range(n):
            show(f"dup {i}", ident[:i + 1] + [i] + ident[i + 1:])
        for a, b in ((3, 7), (5, 9), (6, 10), (7, 11)):
            show(f"dup {a}:{b}", ident[:b] + list(range(a, b)) + ident[b:])
        for a, b in ((2, 6), (4, 8), (9, 13), (9, 17), (13, 17), (17, 21)):
            show(f"dup {a}:{b}", ident[:b] + list(range(a, b)) + ident[b:])
        for a, b in ((2, 6), (9, 17)):
            show(f"append {a}:{b} at end", ident + list(range(a, b)))
        # and into a slot that is expensive to lose: the last layers
        show("dup 22 at end", ident + [22] if 22 < n else ident)
        show("dup 7 at end", ident + [7] if 7 < n else ident)

    model.model.layers = torch.nn.ModuleList(base)


if __name__ == "__main__":
    main()
