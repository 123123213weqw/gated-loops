"""Rewrite a checkpoint saved at an arbitrary loop depth into the base-depth form.

With a shared middle block, the state dict of a model whose stack was repeated
L times lists the coda layers at shifted indices (e.g. 30..37 instead of 20..27).
Loading that into a model built at another depth writes coda weights into the
shared block and leaves the real coda untouched. So: always store the base form,
load it into the base model with strict=True, and only then repeat the stack.

    python3 canonicalize.py in.pt out.pt --lo 10 --hi 20 --base_n 28
"""

import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--lo", type=int, required=True)
    ap.add_argument("--hi", type=int, required=True)
    ap.add_argument("--base_n", type=int, required=True)
    args = ap.parse_args()

    ck = torch.load(args.src, map_location="cpu")
    sd = ck["state"]
    idx = [int(k.split(".")[2]) for k in sd if k.startswith("model.layers.")]
    n = max(idx) + 1
    loops = (n - args.base_n) // (args.hi - args.lo) + 1
    assert n == args.base_n + (args.hi - args.lo) * (loops - 1), f"odd depth {n}"

    out = {}
    for k, v in sd.items():
        if k.startswith("model.layers."):
            parts = k.split(".")
            i = int(parts[2])
            if loops > 1 and i >= args.hi:
                i -= (args.hi - args.lo) * (loops - 1)
            k = ".".join(parts[:2] + [str(i)] + parts[3:])
        out[k] = v
    ck["state"] = out
    ck["saved_at_loops"] = loops
    torch.save(ck, args.dst)
    print(f"{args.src}: {n} layers (loops={loops}) -> {args.dst}: base form, "
          f"{len(out)} tensors")


if __name__ == "__main__":
    main()
