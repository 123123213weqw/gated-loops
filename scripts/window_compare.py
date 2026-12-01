"""Matched-width window comparison: the same 4-layer loop at several depths.

The section-13 comparison put a 4-layer loop (2:6) against an 8-layer one
(9:17), so position and width were confounded. The runs in retrofit8/9 repeat
2:6, 5:9, 9:13 and 17:21 at equal width, equal FLOPs and equal tokens, three
seeds. retrofit10 repeats the same five arms, trained identically, scored on a
validation file with no text shared with the training file.

This prints per-seed loss at equal tokens (step 2000) and at equal FLOPs
(final), with paired bootstrap intervals over validation blocks. Loss of the
first named minus the second, so positive means the first is worse.

    python3 scripts/window_compare.py --set r9     # results/retrofit8 + retrofit9
    python3 scripts/window_compare.py --set r10    # results/retrofit10
"""

import argparse
import glob
import json
import os
import random

SETS = {
    "r9": [("dense", "r8_dense_s"), ("2:6", "r8_win25_s"), ("5:9", "w5_9_s"),
           ("9:13", "w9_13_s"), ("17:21", "w17_21_s")],
    "r10": [("dense", "c_dense_s"), ("2:6", "c_2_6_s"), ("5:9", "c_5_9_s"),
            ("9:13", "c_9_13_s"), ("17:21", "c_17_21_s")],
}
CONTRASTS = [("vs dense", "dense"), ("vs 2:6", "2:6")]


def rows(results, tag):
    hits = glob.glob(os.path.join(results, "retrofit*", f"{tag}.jsonl"))
    if not hits:
        return []
    return [json.loads(l) for l in open(hits[0]) if '"blocks"' in l]


def pick(rs, at):
    if at == "final":
        return rs[-1]
    ok = [r for r in rs if r["step"] <= int(at)]
    return ok[-1] if ok else None


def blocks(rec):
    vals = list(rec["blocks"].values())
    assert len(vals) == 1, "run with --eval_depths 0 so only the trained depth is scored"
    return vals[0]


def boot(d, n=4000):
    rng = random.Random(0)
    N = len(d)
    means = sorted(sum(d[rng.randrange(N)] for _ in range(N)) / N for _ in range(n))
    return sum(d) / N, means[int(0.025 * n)], means[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--set", dest="which", default="r9", choices=sorted(SETS))
    ap.add_argument("--at", default="2000", help="a step number, or final")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--blocks", default="", help="score only these blocks, as start:end, e.g. 0:128")
    args = ap.parse_args()
    arms, seeds = SETS[args.which], args.seeds
    lo, hi = (0, None) if not args.blocks else (int(x) if x else None for x in args.blocks.split(":"))
    lo = lo or 0
    final = args.at == "final"
    label = "equal FLOPs (final)" if final else f"equal tokens (step {args.at})"
    if args.blocks:
        label += f", blocks {args.blocks}"

    got, nblocks = {}, {}
    print(f"\n=== {args.which}: {label}")
    print(f"{'arm':7s}" + "".join(f"{'seed' + str(s):>13s}" for s in seeds) + f"{'mean':>10s}")
    for name, prefix in arms:
        per, means, cells = [], [], []
        for s in seeds:
            rs = rows(args.results, f"{prefix}{s}")
            rec = pick(rs, args.at) if rs else None
            if rec is None:
                per.append(None)
                cells.append(f"{'--':>13s}")
                continue
            b = blocks(rec)[lo:hi]
            assert b, "--blocks asks for more than was scored"
            nblocks[name] = len(b)
            per.append(b)
            m = sum(b) / len(b)
            means.append(m)
            cells.append(f"{m:10.4f}" + (f" @{rec['step']}" if final and rec["step"] < 3000 else ""))
        got[name] = per
        print(f"{name:7s}" + "".join(cells) + (f"{sum(means) / len(means):10.4f}" if means else ""))
    if nblocks:
        counts = sorted(set(nblocks.values()))
        print(f"({counts[0] if len(counts) == 1 else counts} blocks per eval"
              f"{'' if len(counts) == 1 else ': NOT the same for every arm'})")

    for title, ref in CONTRASTS:
        print(f"\npaired over blocks, arm minus {ref} (negative is better):")
        for name, _ in arms:
            if name == ref:
                continue
            diffs = []
            for s in seeds:
                a, b = got[name][s], got[ref][s]
                if a is None or b is None or len(a) != len(b):
                    continue
                diffs.append(boot([x - y for x, y in zip(a, b)]))
            if not diffs:
                continue
            mu = sum(d[0] for d in diffs) / len(diffs)
            sd = (sum((d[0] - mu) ** 2 for d in diffs) / max(1, len(diffs) - 1)) ** 0.5
            excl = sum(1 for m, lo, hi in diffs if lo * hi > 0)
            print(f"  {name:7s} " + " ".join(f"{m:+.4f}[{lo:+.4f},{hi:+.4f}]" for m, lo, hi in diffs)
                  + f"   mean {mu:+.4f} sd {sd:.4f}   {excl}/{len(diffs)} seeds exclude 0")


if __name__ == "__main__":
    main()
