"""Paired comparison of retrofit runs from their per-block validation losses.

Both runs are scored on the same validation blocks in the same order, so the
difference is computed block by block and bootstrapped over blocks. That removes
the shared difficulty of the text from the error bar.

    python3 verify_stats.py --dir runs/retrofit8 --a dense_s0,dense_s1 \
        --b loop2_s0,loop2_s1 --at final
"""

import argparse
import json
import os
import random


def rows_of(d, tag):
    path = os.path.join(d, tag + ".jsonl")
    return [json.loads(l) for l in open(path) if '"blocks"' in l]


def trained_blocks(rec):
    blocks = rec["blocks"]
    assert len(blocks) == 1, "run with --eval_depths 0 so only the trained depth is scored"
    return list(blocks.values())[0]


def pick(rows, at):
    if not rows:
        raise SystemExit("no eval records")
    if at == "final":
        return rows[-1]
    if at == "min":
        step = min(rows, key=lambda r: r["val"][list(r["val"])[0]])["step"]
        return next(r for r in rows if r["step"] == step)
    step = max(r["step"] for r in rows if r["step"] <= int(at))
    return next(r for r in rows if r["step"] == step)


def boot(a, b, n=4000):
    rng = random.Random(0)
    d = [x - y for x, y in zip(a, b)]
    N = len(d)
    means = sorted(sum(d[rng.randrange(N)] for _ in range(N)) / N for _ in range(n))
    return sum(d) / N, means[int(0.025 * n)], means[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--a", required=True, help="comma list, one per seed")
    ap.add_argument("--b", required=True)
    ap.add_argument("--at", default="final", help="final | min | a step number")
    ap.add_argument("--name_a", default="A")
    ap.add_argument("--name_b", default="B")
    args = ap.parse_args()

    A, B = args.a.split(","), args.b.split(",")
    diffs = []
    for ta, tb in zip(A, B):
        ra, rb = pick(rows_of(args.dir, ta), args.at), pick(rows_of(args.dir, tb), args.at)
        ba, bb = trained_blocks(ra), trained_blocks(rb)
        assert len(ba) == len(bb), "different numbers of eval blocks"
        m, lo, hi = boot(ba, bb)
        ma, mb = sum(ba) / len(ba), sum(bb) / len(bb)
        diffs.append(m)
        print(f"{ta} - {tb}  step {ra['step']}/{rb['step']}  "
              f"{args.name_a} {ma:.4f}  {args.name_b} {mb:.4f}  "
              f"diff {m:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]"
              f"{'  (CI excludes 0)' if lo * hi > 0 else '  (CI includes 0)'}")
    if len(diffs) > 1:
        mu = sum(diffs) / len(diffs)
        sd = (sum((x - mu) ** 2 for x in diffs) / (len(diffs) - 1)) ** 0.5
        print(f"over {len(diffs)} seeds: mean diff {mu:+.4f}, sd {sd:.4f}, "
              f"range [{min(diffs):+.4f}, {max(diffs):+.4f}]")


if __name__ == "__main__":
    main()
