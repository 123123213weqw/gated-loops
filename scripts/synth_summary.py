"""Synthetic re-verification summary: final accuracy at each run's trained depth.

Looped runs train at L=6 (4 shared layers); unlooped runs are plain stacks of
distinct layers evaluated at L=1.

    python3 scripts/synth_summary.py results/loopgate
"""

import json
import os
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/loopgate"
GROUPS = [
    ("loop 4 layers x6 (3.2M)", ["t24_fixed", "v_fixed_s1", "v_fixed_s2"], "6"),
    ("plain 24 layers (19.0M)", ["v_plain24_s0", "v_plain24_s1", "v_plain24_s2"], "1"),
    ("plain 16 layers (12.7M)", ["v_plain16_s0", "v_plain16_s1", "v_plain16_s2"], "1"),
]
KEYS = ["ptr1", "ptr2", "ptr3", "ptr4", "ptr5", "ptr6", "ptr7", "ptr8"]


def final(tag):
    path = os.path.join(ROOT, f"{tag}.jsonl")
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path) if '"acc"' in l]
    return rows[-1] if rows else None


print(f"{'run':26s} {'depth':>5s} " + " ".join(f"{k[-2:]}-hop" for k in KEYS))
for name, tags, depth in GROUPS:
    accs = []
    for tag in tags:
        r = final(tag)
        if r is None:
            print(f"{name:26s} missing {tag}")
            continue
        a = r["acc"][depth]
        accs.append([a.get(k, 0.0) for k in KEYS])
        print(f"{tag:26s} L={depth:>2s} " + " ".join(f"{v:5.3f}" for v in accs[-1])
              + f"   (step {r['step']})")
    if accs:
        n = len(accs)
        mean = [sum(col) / n for col in zip(*accs)]
        rng = [max(col) - min(col) for col in zip(*accs)]
        print(f"{'  mean of ' + str(n):26s}       " + " ".join(f"{v:5.3f}" for v in mean))
        print(f"{'  seed range':26s}       " + " ".join(f"{v:5.3f}" for v in rng))

print("\nlooped model away from its trained depth (L=6), mean of 3 seeds:")
for L in ["1", "2", "3", "4", "6", "8"]:
    accs = [[final(t)["acc"].get(L, {}).get(k, 0.0) for k in KEYS] for t in GROUPS[0][1]]
    mean = [sum(col) / len(accs) for col in zip(*accs)]
    print(f"  L={L:>2s} " + " ".join(f"{v:5.3f}" for v in mean))
