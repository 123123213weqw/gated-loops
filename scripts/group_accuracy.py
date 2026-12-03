"""Grouped accuracy for the extra problem sets: by template, by change, by subject.

The problem files carry the grouping fields (GSM-Symbolic's template, GSM-Plus's
perturbation type, MATH's level and subject); the score files carry one ok per
problem in the same order. For two arms this prints the accuracy on each group
and how many groups favour each, which is a sign test that does not assume the
problems within a group are independent.

    python3 scripts/group_accuracy.py --bench gsmsym --field template --arms mid12_s0,dense12_s0
    python3 scripts/group_accuracy.py --bench math --field level --arms loop12_s0,dense12_s0
"""

import argparse
import collections
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results/math_scratch")
ap.add_argument("--bench", default="gsmsym")
ap.add_argument("--field", default="template")
ap.add_argument("--arms", required=True, help="comma separated run tags, two of them")
ap.add_argument("--top", type=int, default=0, help="print this many groups at each end of the difference")
args = ap.parse_args()

a, b = args.arms.split(",")
probs = [json.loads(l) for l in open(os.path.join(args.results, "problems", f"{args.bench}.jsonl"))]
groups = [p.get(args.field, "") for p in probs]
ok = {t: [json.loads(l)["ok"] for l in open(os.path.join(args.results, "eval", f"{t}.{args.bench}.jsonl"))] for t in (a, b)}
assert all(len(v) == len(probs) for v in ok.values()), "score file and problem file differ in length"

acc = {}
for t, v in ok.items():
    by = collections.defaultdict(list)
    for g, x in zip(groups, v):
        by[g].append(x)
    acc[t] = {g: sum(xs) / len(xs) for g, xs in by.items()}

gs = sorted(acc[a])
diffs = [(g, acc[a][g] - acc[b][g], len([1 for gg in groups if gg == g])) for g in gs]
mean_a = sum(ok[a]) / len(ok[a])
mean_b = sum(ok[b]) / len(ok[b])
print(f"{a} {mean_a:.4f}   {b} {mean_b:.4f}   difference {mean_a - mean_b:+.4f}")
sizes = sorted({n for _, _, n in diffs})
print(f"{len(gs)} groups, {sizes[0]}" + (f"-{sizes[-1]}" if len(sizes) > 1 else "") + " problems each")
win = sum(1 for _, d, _ in diffs if d > 0)
lose = sum(1 for _, d, _ in diffs if d < 0)
print(f"{a} is ahead in {win} of {len(gs)} groups, behind in {lose}")
if args.top:
    diffs.sort(key=lambda x: x[1])
    print("  lowest:")
    for g, d, n in diffs[:args.top]:
        print(f"    {g}: {acc[a][g]:.3f} against {acc[b][g]:.3f}  ({d:+.3f}, n={n})")
    print("  highest:")
    for g, d, n in diffs[-args.top:]:
        print(f"    {g}: {acc[a][g]:.3f} against {acc[b][g]:.3f}  ({d:+.3f}, n={n})")
