"""Figure for section 17, part two: loss against parameters.

The dense models are a curve: 6, 8, 12, 16, 20 and 24 distinct layers. The
loops are points below that curve: the same loss for fewer parameters, at the
cost of passes. Reads results/math_scratch.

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
LOOPS = [("loop-6x4", "loop6x4_s", 21.2, 24), ("loop-8x3", "loop8x3_s", 28.3, 24), ("loop-12x2", "loop12_s", 42.5, 24),
         ("mid-12", "mid12_s", 42.5, 20), ("adjacent-12x2", "adj12_s", 42.5, 24), ("mid-12x3", "mid12x3_s", 42.5, 28)]


def curve(tag):
    steps = {}
    for s in (0, 1, 2):
        path = os.path.join(args.root, args.dir, f"{tag}{s}.jsonl")
        if not os.path.exists(path):
            continue
        rows = [r for r in map(json.loads, open(path)) if "samples" in r]
        steps[s] = (rows[-1]["step"], sum(rows[-1]["samples"]) / len(rows[-1]["samples"]))
    return steps


fig, ax = plt.subplots(figsize=(6.6, 4.4))
xs, ys = [], []
for name, tag, params in DENSE:
    c = {s: v for s, v in curve(tag).items() if v[0] >= 24000}
    if not c:
        continue
    m = sum(v[1] for v in c.values()) / len(c)
    xs.append(params)
    ys.append(m)
    ax.scatter([params], [m], color="#333333", zorder=3, s=18)
    ax.annotate(f"{name}\n{m:.4f}", (params, m), textcoords="offset points", xytext=(4, 6), fontsize=6.5)
ax.plot(xs, ys, color="#333333", lw=1.2, label="dense")
for name, tag, params, passes in LOOPS:
    c = {s: v for s, v in curve(tag).items() if v[0] >= 24000}
    if not c:
        continue
    m = sum(v[1] for v in c.values()) / len(c)
    ax.scatter([params], [m], color="#d62728", marker="^", zorder=4, s=28)
    ax.annotate(f"{name} ({passes} passes)\n{m:.4f}", (params, m), textcoords="offset points", xytext=(6, -12), fontsize=6.5)
ax.set_xlabel("parameters in the body (millions)")
ax.set_ylabel("loss on held-out solutions")
ax.set_title("trained from scratch on maths word problems, 24,000 steps\nfinished seeds only; triangles are loops, at 20-28 passes per token", fontsize=9)
ax.grid(alpha=0.25, lw=0.5)
fig.tight_layout()
path = os.path.join(args.out, args.name)
fig.savefig(path, dpi=160)
print("wrote", path)
