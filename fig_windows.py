"""Figure for section 13: four 4-layer windows at four depths, against dense.

Loss relative to the dense arm at the same step, mean of three seeds. Below the
line the loop is ahead.

  --set r10   retrofit10: the five arms trained on the cleaned pool and scored
              on 512 validation blocks (default)
  --set r9    retrofit8/9: the earlier run, scored on the first 128 blocks
  --dense matched   the dense arm on the loop's own schedule, 3086 steps
              (retrofit11, default with r10): every step is equal tokens and
              the same point of the cosine
  --dense long      the dense arm on its 3600-step cosine, which runs to equal
              FLOPs; at any step before the end the loop arms are further down
              their schedule than it is

    python3 fig_windows.py results figures --set r10
    python3 fig_windows.py results figures --set r9 --dense long --name fig9_long_cosine.png
"""

import argparse
import json
import os
import statistics as st
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("root", nargs="?", default="results")
ap.add_argument("out", nargs="?", default="figures")
ap.add_argument("--set", dest="which", default="r10", choices=["r9", "r10"])
ap.add_argument("--blocks", default="", help="score only these blocks, as start:end")
ap.add_argument("--name", default="fig9_matched_windows.png")
ap.add_argument("--dense", default="matched", choices=["long", "matched"])
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

LOOPS = [("2:6, front", "#1f77b4", "-"), ("5:9, front", "#d62728", "-"),
         ("9:13, middle", "#2ca02c", "--"), ("17:21, back", "#9467bd", "--")]
PREFIX = {
    "r10": {"dense": ("retrofit10", "c_dense_s"), "2:6": ("retrofit10", "c_2_6_s"),
            "5:9": ("retrofit10", "c_5_9_s"), "9:13": ("retrofit10", "c_9_13_s"),
            "17:21": ("retrofit10", "c_17_21_s")},
    "r9": {"dense": ("retrofit8", "r8_dense_s"), "2:6": ("retrofit8", "r8_win25_s"),
           "5:9": ("retrofit9", "w5_9_s"), "9:13": ("retrofit9", "w9_13_s"),
           "17:21": ("retrofit9", "w17_21_s")},
}[args.which]
PREFIX["dense_matched"] = ("retrofit11", "cd12_s")
lo, hi = (0, None) if not args.blocks else (int(x) if x else None for x in args.blocks.split(":"))
lo = lo or 0


def curve(prefix):
    """({step: mean loss} per seed, number of scored blocks)"""
    group, tag = PREFIX[prefix]
    per_seed, n = [], None
    for s in (0, 1, 2):
        path = os.path.join(args.root, group, f"{tag}{s}.jsonl")
        if not os.path.exists(path):
            continue
        rows = [r for r in map(json.loads, open(path)) if "blocks" in r]
        per_seed.append({r["step"]: st.mean(list(r["blocks"].values())[0][lo:hi]) for r in rows})
        n = len(list(rows[0]["blocks"].values())[0][lo:hi])
    return per_seed, n


dense, n_blocks = curve("dense" if args.dense == "long" else "dense_matched")
fig, ax = plt.subplots(figsize=(6.4, 4.3))
ax.axhline(0, color="k", lw=0.7)
peaks, troughs = [], []
for (label, colour, style), key in zip(LOOPS, ("2:6", "5:9", "9:13", "17:21")):
    arm, _ = curve(key)
    steps = sorted(set.intersection(*(set(a) for a in arm)) & set.intersection(*(set(d) for d in dense)))
    diff = [st.mean(a[k] - d[k] for a, d in zip(arm, dense)) for k in steps]
    peaks.append(max(diff))
    troughs.append(min(diff))
    ax.plot(steps, diff, style, color=colour, lw=1.4, label=f"loop x2 on {label} ({len(arm)} seeds)")
ax.axvline(2000, color="k", lw=0.6, ls=":")
ax.axvline(3086, color="k", lw=0.6, ls=":")
top, bottom = max(peaks), min(troughs + [0])
if args.dense == "long":
    ax.set_ylim(bottom - 0.15 * abs(bottom) - 0.002, top * 1.42)
    ax.text(2010, top * 1.02, "step 2000:\nequal tokens", fontsize=7, va="top")
    ax.text(3076, top * 1.02, "3086: equal FLOPs", fontsize=7, ha="right", va="top")
    ax.set_ylabel("loss minus the dense arm at the same step")
    sub = f"SmolLM2-1.7B, {n_blocks} validation blocks, mean of 3 seeds"
else:
    ax.set_ylim(min(0, bottom) - 0.15 * top - 0.002, top * 1.3)
    ax.text(2010, top * 1.05, "step 2000", fontsize=7, va="top")
    ax.text(3050, top * 1.05, "last step, 3086", fontsize=7, ha="right", va="top")
    ax.set_ylabel("loss minus the dense model on the same schedule")
    sub = f"against the dense model trained on the loop's own 3086-step schedule\nSmolLM2-1.7B, {n_blocks} validation blocks, mean of 3 seeds"
ax.set_xlabel("fine-tuning step")
ax.set_title(f"a 4-layer block run twice, placed at four depths\n" + sub, fontsize=10)
ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
ax.grid(alpha=0.25, lw=0.5)
fig.tight_layout()
path = os.path.join(args.out, args.name)
fig.savefig(path, dpi=160)
print("wrote", path)
