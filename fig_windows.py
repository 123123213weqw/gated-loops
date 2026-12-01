"""Figure for section 13: four 4-layer windows at three depths, against dense.

Loss relative to the dense arm at the same step, mean of three seeds. Below the
line the loop is ahead at equal tokens. The dense arm runs to 3600 steps and
the loop arms to 3086, which is where equal FLOPs lands.

    python3 fig_windows.py results figures
"""

import json
import os
import statistics as st
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(OUT, exist_ok=True)

ARMS = [
    ("2:6, front", "retrofit8", "r8_win25_s", "#1f77b4", "-"),
    ("5:9, front", "retrofit9", "w5_9_s", "#d62728", "-"),
    ("9:13, middle", "retrofit9", "w9_13_s", "#2ca02c", "--"),
    ("17:21, back", "retrofit9", "w17_21_s", "#9467bd", "--"),
]
DENSE = ("retrofit8", "r8_dense_s")


def curve(group, prefix):
    per_seed = []
    for s in (0, 1, 2):
        path = os.path.join(ROOT, group, f"{prefix}{s}.jsonl")
        if not os.path.exists(path):
            continue
        per_seed.append({r["step"]: st.mean(list(r["blocks"].values())[0])
                         for r in map(json.loads, open(path)) if "blocks" in r})
    return per_seed


dense = curve(*DENSE)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.axhline(0, color="k", lw=0.7)
for label, group, prefix, colour, style in ARMS:
    arm = curve(group, prefix)
    steps = sorted(set.intersection(*(set(a) for a in arm)) & set.intersection(*(set(d) for d in dense)))
    diff = [st.mean(a[k] - d[k] for a, d in zip(arm, dense)) for k in steps]
    ax.plot(steps, diff, style, color=colour, lw=1.4, label=f"loop x2 on {label} ({len(arm)} seeds)")
ax.axvline(2000, color="k", lw=0.6, ls=":")
ax.axvline(3086, color="k", lw=0.6, ls=":")
ax.text(2010, ax.get_ylim()[1] * 0.86, "step 2000:\nequal tokens", fontsize=7, va="top")
ax.text(3076, ax.get_ylim()[1] * 0.86, "3086: equal FLOPs", fontsize=7, ha="right", va="top")
ax.set_xlabel("fine-tuning step")
ax.set_ylabel("loss minus dense at the same step")
ax.set_title("a 4-layer block run twice, placed at four depths (SmolLM2-1.7B)")
ax.legend(fontsize=8, frameon=False)
ax.grid(alpha=0.25, lw=0.5)
fig.tight_layout()
path = os.path.join(OUT, "fig9_matched_windows.png")
fig.savefig(path, dpi=160)
print("wrote", path)
