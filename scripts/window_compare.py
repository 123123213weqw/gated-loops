"""Matched-width window comparison: the same 4-layer loop at three depths.

The section-13 comparison put a 4-layer loop (2:6) against an 8-layer one
(9:17), so position and width were confounded. run32 repeats 2:6, 9:13 and
17:21 at equal width, equal FLOPs and equal tokens, three seeds, and this
script produces the table: per-seed loss at equal tokens (step 2000) and at
equal FLOPs (final), with paired bootstrap CIs over validation blocks.

    python3 scripts/window_compare.py --r8 results/retrofit8 --r9 results/retrofit9
"""

import argparse
import json
import os
import random

ARMS = [
    ("dense       24 pass", "retrofit8", "r8_dense_s"),
    ("2:6   front cheap", "retrofit8", "r8_win25_s"),
    ("5:9   front costly", "retrofit9", "w5_9_s"),
    ("9:13  middle cheap", "retrofit9", "w9_13_s"),
    ("17:21 back costly", "retrofit9", "w17_21_s"),
]
SEEDS = (0, 1, 2)


def rows(dirpath, prefix, seed):
    path = os.path.join(dirpath, f"{prefix}{seed}.jsonl")
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if '"blocks"' in l]


def pick(rs, at):
    if at == "final":
        return rs[-1]
    ok = [r for r in rs if r["step"] <= int(at)]
    return ok[-1]


def blocks(rec):
    vals = list(rec["blocks"].values())
    assert len(vals) == 1
    return vals[0]


def boot(diff, n=4000):
    rng = random.Random(0)
    N = len(diff)
    means = sorted(sum(diff[rng.randrange(N)] for _ in range(N)) / N for _ in range(n))
    return sum(diff) / N, means[int(0.025 * n)], means[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r8", default="results/retrofit8")
    ap.add_argument("--r9", default="results/retrofit9")
    ap.add_argument("--at", default="2000")
    args = ap.parse_args()
    dirs = {"retrofit8": args.r8, "retrofit9": args.r9}
    label = "equal tokens (step 2000)" if args.at != "final" else "equal FLOPs (final)"

    got = {}
    print(f"\n=== {label}")
    print(f"{'arm':22s} " + " ".join(f"{'seed' + str(s):>10s}" for s in SEEDS) + "     mean")
    for name, group, prefix in ARMS:
        means, per_seed, steps = [], [], []
        for s in SEEDS:
            rs = rows(dirs[group], prefix, s)
            if not rs:
                per_seed.append(None)
                continue
            rec = pick(rs, args.at)
            if args.at == "final" and rec["step"] < 3000:
                steps.append(f"@{rec['step']}")
            else:
                steps.append("")
            b = blocks(rec)
            per_seed.append(b)
            means.append(sum(b) / len(b))
        got[name] = per_seed
        cells = [f"{m:10.4f}{st}" if m is not None else f"{'--':>10s}"
                 for m, st in zip(means, steps)]
        print(f"{name:22s} " + " ".join(cells)
              + (f"  {sum(means)/len(means):8.4f}" if means else ""))

    ref = "dense       24 pass"
    print("\npaired over blocks, arm minus dense (negative is better):")
    for name, _, _ in ARMS[1:]:
        diffs = []
        for s in SEEDS:
            a, b = got[name][s], got[ref][s]
            if a is None or b is None:
                continue
            m, lo, hi = boot([x - y for x, y in zip(a, b)])
            diffs.append((m, lo, hi))
        if diffs:
            mu = sum(d[0] for d in diffs) / len(diffs)
            sd = (sum((d[0] - mu) ** 2 for d in diffs) / max(1, len(diffs) - 1)) ** 0.5
            stars = "" if any(d[1] * d[2] < 0 for d in diffs) else "  all seeds exclude 0"
            print(f"  {name:22s} " + " ".join(
                f"{m:+.4f}[{lo:+.4f},{hi:+.4f}]" for m, lo, hi in diffs)
                + f"   mean {mu:+.4f} sd {sd:.4f}{stars}")

    print("\npaired over blocks, arm minus front 2:6:")
    for name in ("5:9   front costly", "9:13  middle cheap", "17:21 back costly"):
        diffs = []
        for s in SEEDS:
            a, b = got[name][s], got["2:6   front cheap"][s]
            if a is None or b is None:
                continue
            m, lo, hi = boot([x - y for x, y in zip(a, b)])
            diffs.append((m, lo, hi))
        if diffs:
            mu = sum(d[0] for d in diffs) / len(diffs)
            sd = (sum((d[0] - mu) ** 2 for d in diffs) / max(1, len(diffs) - 1)) ** 0.5
            print(f"  {name:22s} " + " ".join(
                f"{m:+.4f}[{lo:+.4f},{hi:+.4f}]" for m, lo, hi in diffs)
                + f"   mean {mu:+.4f} sd {sd:.4f}")


if __name__ == "__main__":
    main()
