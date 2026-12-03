"""Figure for section 17: the from-scratch arms on maths, trained from random weights.

Left: loss on the solution tokens of the held-out problems over training, mean
over the seeds that have reached each step. Right: the looped stacks against
the dense model with as many parameters and against the one with as many
passes, thin lines one seed each and the thick line their mean.

    python3 fig_scratch.py results figures
"""

import argparse
import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("root", nargs="?", default="results")
ap.add_argument("out", nargs="?", default="figures")
ap.add_argument("--dir", default="math_scratch")
ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
ap.add_argument("--name", default="fig10_from_scratch.png")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

ARMS = [("dense-24", "dense24_s", "#4c4c4c", "-"), ("dense-12", "dense12_s", "#1f77b4", "-"),
        ("loop-12x2", "loop12_s", "#d62728", "-"), ("adjacent-12x2", "adj12_s", "#ff7f0e", "--"),
        ("mid-12", "mid12_s", "#9467bd", "--")]
CONTRASTS = [("loop-12x2 minus dense-12", "loop12_s", "dense12_s", "#d62728", "-"),
             ("loop-12x2 minus dense-24", "loop12_s", "dense24_s", "#d62728", "--")]


def curve(tag):
    """{step: loss on the solution tokens} per seed that has a log"""
    out = []
    for s in args.seeds:
        path = os.path.join(args.root, args.dir, f"{tag}{s}.jsonl")
        if not os.path.exists(path):
            continue
        rows = [r for r in map(json.loads, open(path)) if "samples" in r]
        if rows:
            out.append({r["step"]: r["val_tokens"] for r in rows})
    return out


curves = {name: curve(tag) for name, tag, _, _ in ARMS}
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.3))
for name, tag, colour, style in ARMS:
    if not curves[name]:
        continue
    steps = sorted(set.intersection(*(set(c) for c in curves[name])))
    if steps[0] == 0:
        steps = steps[1:]
    end = max(k for cs in curves.values() for c in cs for k in c)   # the step the finished runs reach
    done = sum(max(c) >= end for c in curves[name])
    ax.plot(steps, [st.mean(c[k] for c in curves[name]) for k in steps], style, color=colour, lw=1.4,
            label=f"{name} ({done} of {len(curves[name])} seeds to step {end:,})")
ax.set_xlabel("step")
ax.set_ylabel("loss on held-out solutions")
ax.set_ylim(0.38, 1.0)
ax.set_title("trained from random weights on maths word problems", fontsize=10)
ax.legend(fontsize=8, frameon=False)
ax.grid(alpha=0.25, lw=0.5)
bx.axhline(0, color="k", lw=0.7)
for label, ta, tb, colour, style in CONTRASTS:
    per = []
    for k in args.seeds:
        pa, pb = (os.path.join(args.root, args.dir, f"{t}{k}.jsonl") for t in (ta, tb))
        if not (os.path.exists(pa) and os.path.exists(pb)):
            continue
        ra = {r["step"]: r["val_tokens"] for r in map(json.loads, open(pa)) if "samples" in r}
        rb = {r["step"]: r["val_tokens"] for r in map(json.loads, open(pb)) if "samples" in r}
        steps = [s for s in sorted(set(ra) & set(rb)) if s > 0]
        if steps:
            per.append({s: ra[s] - rb[s] for s in steps})
    if not per:
        continue
    common = sorted(set.intersection(*(set(c) for c in per)))
    for c in per:
        bx.plot(sorted(c), [c[s] for s in sorted(c)], color=colour, lw=0.5, alpha=0.45)
    end = max(k for c in per for k in c)
    bx.plot(common, [st.mean(c[k] for c in per) for k in common], style, color=colour, lw=1.6,
            label=f"{label} ({sum(max(c) >= end for c in per)} seeds to step {end:,})")
bx.set_xlabel("step")
bx.set_ylabel("loss, first minus second")
bx.axvline(24000, color="k", lw=0.6, ls=":")
bx.set_ylim(-0.03, 0.016)
bx.set_title("the loop against its two dense brackets", fontsize=10)
bx.legend(fontsize=8, frameon=False)
bx.grid(alpha=0.25, lw=0.5)
fig.tight_layout()
path = os.path.join(args.out, args.name)
fig.savefig(path, dpi=160)
print("wrote", path)
