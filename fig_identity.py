"""Figure for section 15: what each layer is worth, and what a second pass costs.

Parses the logs written by layer_identity.py.

    python3 fig_identity.py results/identity figures
"""

import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = sys.argv[1] if len(sys.argv) > 1 else "results/identity"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(OUT, exist_ok=True)

LINE = re.compile(r"^\s{2}(.+?)\s+([+-]\d+\.\d+)\s+\[([+-]\d+\.\d+), ([+-]\d+\.\d+)\]")

LOGS = {
    "SmolLM2-1.7B": ("full_smol17.log", "dup_all_smol17.log", "#1f77b4"),
    "Qwen3-1.7B": ("full_qwen3_17.log", "full_qwen3_17.log", "#d62728"),
}


def rows(path, prefix):
    out = {}
    for line in open(os.path.join(SRC, path)):
        m = LINE.match(line)
        if not m:
            continue
        name = m.group(1).strip()
        if name.startswith(prefix):
            key = name[len(prefix):].strip()
            if key.isdigit():
                out[int(key)] = float(m.group(2))
    return out


fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for label, (full, dup, colour) in LOGS.items():
    ab = rows(full, "ablate")
    du = rows(dup, "dup")
    for ax, data, title in ((axes[0], ab, "what a layer is worth"),
                            (axes[1], du, "what a second pass costs")):
        ax.plot(sorted(data), [data[k] for k in sorted(data)], "o-", ms=3.2,
                lw=1.1, color=colour, label=label)
        ax.set_title(title)
        ax.set_xlabel("layer removed" if ax is axes[0] else "layer run twice")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_yscale("symlog", linthresh=0.03)
        ax.set_ylim(-0.12, 40)
        ax.legend(fontsize=8, frameon=False)
        ax.grid(alpha=0.25, lw=0.5)

# annotate the load-bearing layers, offset so the two models do not collide
for label, (full, dup, colour) in LOGS.items():
    ab = rows(full, "ablate")
    for k in sorted(ab, key=lambda k: -ab[k])[:1]:
        axes[0].annotate(f"L{k}: {ab[k]:.1f}", (k, ab[k]), fontsize=7, color=colour,
                         textcoords="offset points", clip_on=True,
                         xytext=(6, 4) if "SmolLM2" in label else (10, -12))
axes[0].set_xlim(-1.5, 30)
axes[0].set_ylabel("validation loss change (nats)")
axes[1].set_ylabel("validation loss change (nats)")

fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig8_layer_identity.png"), dpi=160)
print("wrote", os.path.join(OUT, "fig8_layer_identity.png"))
