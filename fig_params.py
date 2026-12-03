"""Figure for section 17, part two: loss against parameters.

The dense models are a curve, 6 to 24 distinct layers. The loops are points
below it: the same loss for fewer parameters, at the cost of passes. Each
loop is read at the same seeds as the dense model it is paired with, so the
two points of a pair come from the same runs' data; where a dense arm has one
seed finished, its loop is read at that seed alone. Reads results/math_scratch.

    python3 fig_params.py results figures
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("root", nargs="?", default="results")
ap.add_argument("out", nargs="?", default="figures")
ap.add_argument("--dir", default="math_scratch")
ap.add_argument("--name", default="fig11_params.png")
args = ap.parse_args()

DENSE = [("dense-6", "dense6_s", 21.2), ("dense-8", "dense8_s", 28.3), ("dense-12", "dense12_s", 42.5),
         ("dense-16", "dense16_s", 56.6), ("dense-20", "dense20_s", 70.7), ("dense-24", "dense24_s", 84.9)]
LOOPS = [("loop-6x4", "loop6x4_s", 21.2, 24, "dense6_s"), ("loop-8x3", "loop8x3_s", 28.3, 24, "dense8_s"),
         ("loop-12x2", "loop12_s", 42.5, 24, "dense12_s"), ("mid-12", "mid12_s", 42.5, 20, "dense12_s"),
         ("adjacent-12x2", "adj12_s", 42.5, 24, "dense12_s"), ("mid-12x3", "mid12x3_s", 42.5, 28, "dense12_s")]


def final(tag):
    """{seed: loss at the last step}, only for runs that reached the planned number of steps"""
    out = {}
    for s in (0, 1, 2):
        path = os.path.join(args.root, args.dir, f"{tag}{s}.jsonl")
        if not os.path.exists(path):
            continue
        rows = [r for r in map(json.loads, open(path)) if "samples" in r]
        if not rows:
            continue
        planned = json.loads(open(path).readline())["config"]["steps"]
        if rows[-1]["step"] < planned:
            continue
        out[s] = sum(rows[-1]["samples"]) / len(rows[-1]["samples"])
    return out


fig, ax = plt.subplots(figsize=(7.4, 4.4))
xs, ys = [], []
for name, tag, params in DENSE:
    c = final(tag)
    if not c:
        continue
    m = sum(c.values()) / len(c)
    xs.append(params)
    ys.append(m)
    ax.scatter([params], [m], color="#333333", zorder=3, s=22)
ax.plot(xs, ys, color="#333333", lw=1.2, label="dense models (n distinct layers)")
for name, tag, params, passes, arm in LOOPS:
    c, base = final(tag), final(arm)
    shared = sorted(set(c) & set(base))
    if not shared:
        continue
    m = sum(c[s] for s in shared) / len(shared)
    ax.scatter([params], [m], color="#d62728", marker="^", zorder=4, s=30,
               label=f"{name}: {passes} passes, {m:.4f} ({len(shared)} seed{'s' if len(shared) > 1 else ''})")
ax.set_xlabel("parameters in the body (millions)")
ax.set_ylabel("loss on held-out solutions")
ax.set_title("trained from scratch on maths word problems, 24,000 steps\n"
             "each loop at the seeds of the dense model at its parameter count", fontsize=9)
ax.grid(alpha=0.25, lw=0.5)
ax.legend(fontsize=6.8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
for name, tag, params in DENSE:
    c = final(tag)
    if c:
        ax.annotate(f"{params:.0f}M", (params, sum(c.values()) / len(c)), textcoords="offset points",
                    xytext=(4, 4), fontsize=6)
fig.tight_layout()
path = os.path.join(args.out, args.name)
fig.savefig(path, dpi=160)
print("wrote", path)
