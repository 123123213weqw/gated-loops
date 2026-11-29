"""Figures for the gated-loop study. One figure per claim.

    python3 figures.py results/ figures/

Raw logs are the jsonl files written by loopgate.py / retrofit.py /
retrofit2.py on the training machine.
"""

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(OUT, exist_ok=True)

C = {"fixed": "#1f77b4", "gate": "#d62728", "rot": "#2ca02c", "plain": "#7f7f7f",
     "control": "#1f77b4", "add": "#ff7f0e", "none": "#1f77b4"}


def load(group, tag):
    path = os.path.join(ROOT, group, f"{tag}.jsonl")
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if '"acc"' in l or '"val"' in l]


def loops_axis(recs, key):
    """accuracy at the final eval, indexed by loop count"""
    last = recs[-1]["acc"]
    L = sorted(last, key=int)
    return [int(x) for x in L], [last[x].get(key, 0.0) for x in L]


# ---------------------------------------------------------------- fig 1
# Looping buys depth that parameters do not: at every model size the 3-hop
# task locks in at exactly L=3, and never at L=1 or L=2.
def fig_depth_not_params():
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    sizes = [("s256", "3.2M", "o", "#1f77b4"), ("s384", "7.2M", "s", "#ff7f0e"),
             ("s512", "12.7M", "^", "#2ca02c")]
    for tag, label, m, c in sizes:
        recs = load("loopgate", tag)
        if not recs:
            continue
        L, acc = loops_axis(recs, "ptr3")
        ax.plot(L, acc, marker=m, color=c, label=f"{label} params")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 3, 4, 8, 16, 32])
    ax.set_xticklabels(["1", "2", "3", "4", "8", "16", "32"])
    ax.set_xlabel("loop count L (4 shared layers each)")
    ax.set_ylabel("3-hop pointer accuracy")
    ax.set_ylim(-0.03, 1.05)
    ax.axvline(3, color="k", ls=":", lw=1)
    ax.text(3.15, 0.5, "hops = 3", fontsize=9)
    ax.set_title("Required depth is set by the task, not the size", fontsize=10)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_depth_vs_params.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- fig 2
# Extra loops are harmless but do not add reasoning: trained on 2 hops, the
# model stays at ceiling out to L=32 and never learns 3/4 hops.
def fig_extra_loops():
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    recs = load("loopgate", "r10_fixed")
    if recs:
        L = sorted(recs[-1]["acc"], key=int)
        for key, label, c in [("ptr1", "1 hop", "#2ca02c"), ("ptr2", "2 hops (trained)",
                               "#1f77b4"), ("ptr3", "3 hops (unseen)", "#d62728"),
                              ("ptr4", "4 hops (unseen)", "#7f7f7f")]:
            ax.plot([int(x) for x in L], [recs[-1]["acc"][x].get(key, 0) for x in L],
                    marker="o", ms=3.5, color=c, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32"])
    ax.set_xlabel("loop count L at test time")
    ax.set_ylabel("pointer accuracy")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("More loops never hurt, and never teach a new hop", fontsize=10)
    ax.legend(frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_extra_loops.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- fig 3
# A multiplicative residual gate is not identifiable: it stays at its
# initial value in a 2.6M model and in a 135M pretrained LM.
def fig_scale_gate_frozen():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    ax = axes[0]
    recs = [r for r in load("loopgate", "r3_gate") if "gates" in r]
    if recs:
        steps = [r["step"] for r in recs]
        for s, c in [("copy", "#1f77b4"), ("ptr1", "#ff7f0e"), ("ptr8", "#2ca02c")]:
            g = [np_mean(r["gates"].get(f"{s}@L4", {})) for r in recs]
            ax.plot(steps, g, color=c, label=s)
        ax.axhline(1 / (1 + 2.718 ** 2), color="k", ls=":", lw=1)
        ax.text(steps[1], 0.125, "init 0.119", fontsize=8)
    ax.set_xlabel("step")
    ax.set_ylabel("mean gate value")
    ax.set_title("2.6M model, 6000 steps", fontsize=9)
    ax.set_ylim(0, 0.6)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    recs = load("retrofit", "rt_gate")
    if recs:
        steps = [r["step"] for r in recs]
        gmin = [min(r["gate"].values()) for r in recs]
        gmax = [max(r["gate"].values()) for r in recs]
        ax.plot(steps, gmax, color="#d62728", label="learned gate (max over layers)")
        ax.plot(steps, gmin, color="#d62728", ls="--", label="learned gate (min)")
        ax.axhline(0.5, color="k", ls=":", lw=1)
        ax.text(steps[1], 0.504, "init 0.500", fontsize=8)
    ax.set_xlabel("step")
    ax.set_ylabel("mean gate value")
    ax.set_ylim(0, 0.6)
    ax.set_title("SmolLM-135M retrofit, 2400 steps", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Residual scale gates never move", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig3_scale_gate_frozen.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- fig 4
# The same gate expressed as a rotation angle is identifiable: it moves,
# and it separates tasks and loop steps.
def fig_rot_gate_learns():
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for s, c in [("copy", "#1f77b4"), ("ptr1", "#ff7f0e")]:
        recs = [r for r in load("loopgate", "r9_rot_lr10_s0") if "gates" in r]
        for step_key, ls in [("t2l-1", "-"), ("t3l-1", "--")]:
            steps = [r["step"] for r in recs]
            v = [r["gates"].get(f"{s}@L4", {}).get(step_key, float("nan")) for r in recs]
            ax.plot(steps, v, ls=ls, color=c,
                    label=f"{s} loop {step_key[1]}")
    ax.axhline(0.268, color="k", ls=":", lw=1)
    ax.text(150, 0.275, "init", fontsize=8)
    ax.set_xlabel("step")
    ax.set_ylabel("rotation angle / pi")
    ax.set_title("Rotation gate learns, and differs by task", fontsize=10)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_rot_gate_learns.png", dpi=160)
    plt.close(fig)


def np_mean(d):
    v = [x for k, x in d.items() if k.startswith("t")]
    return sum(v) / len(v) if v else float("nan")


# ---------------------------------------------------------------- fig 5
# With a compute price the rotation gate shuts the loop off completely
# without losing accuracy.
def fig_skip_saves_compute():
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.3))
    groups = [("r10_skip_p00", "no price", "#1f77b4", "o"),
              ("r10_skip_p01", "price 0.1", "#ff7f0e", "s"),
              ("r10_skip_p03", "price 0.3", "#d62728", "^")]
    sets = ["copy", "ptr1"]
    for tag, label, c, m in groups:
        recs = [r for r in load("loopgate", tag) if "gates" in r]
        if not recs:
            continue
        xs = range(len(sets))
        ex = [np_mean(recs[-1]["gates"].get(f"{s}@L4", {})) for s in sets]
        axes[0].plot(xs, ex, marker=m, color=c, label=label)
        acc = [recs[-1]["acc"]["4"].get(s, 0) for s in sets]
        axes[1].plot(xs, acc, marker=m, color=c, label=label)
    for ax, title in [(axes[0], "tokens still running extra loops"),
                      (axes[1], "accuracy")]:
        ax.set_xticks(range(len(sets)))
        ax.set_xticklabels(sets)
        ax.set_xlabel("eval set (L=4 at test time)")
        ax.set_title(title, fontsize=9)
        ax.set_ylim(-0.03, 1.05)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("A priced gate shuts the loop off without costing accuracy", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig5_skip_saves_compute.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- fig 6
# Looped retrofit of a pretrained LM at GLM-5.4 proportion (+33% passes).
def fig_retrofit():
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    panels = [
        (axes[0], "retrofit2", "middle block looped (+33% passes)",
         [("r2_control", "no loop", "n1", "#1f77b4"),
          ("r2_fixed", "middle 10 layers x2", "n2", "#d62728"),
          ("r2_rot", "loop + rotation gate", "n2", "#2ca02c")]),
        (axes[1], "retrofit", "whole stack looped (+100% passes)",
         [("rt_control", "no loop", "1", "#1f77b4"),
          ("rt_fixed", "whole stack x2", "2", "#d62728"),
          ("rt_gate", "whole stack x2 + gate", "2", "#2ca02c")]),
    ]
    for ax, group, title, runs in panels:
        for tag, label, key, c in runs:
            recs = load(group, tag)
            if not recs:
                continue
            steps = [r["step"] for r in recs]
            ax.plot(steps, [r["val"][key] for r in recs], marker="o", ms=3.5,
                    color=c, label=f"{label} (val)")
            ax.plot(steps, [r["loss"] for r in recs], ls=":", color=c, alpha=0.7)
        ax.set_xlabel("step")
        ax.set_ylabel("cross-entropy (solid: val, dotted: train)")
        ax.set_title(title, fontsize=9)
        ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.22))
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig6_retrofit.png", dpi=160, bbox_inches="tight")
    plt.close(fig)



# ---------------------------------------------------------------- fig 7
# Pricing compute before the model has learned to use the loop locks the
# depth shut. With no price the gate stays open and 3-hop is learned; with a
# price it closes within the first 2k steps, before the curriculum reaches
# 3-hop, and 3-hop is then never learned.
def fig_price_locks_depth():
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    groups = [("d_skip_p00", "no price", "#1f77b4"),
              ("d_skip_p01", "price 0.1", "#ff7f0e"),
              ("d_skip_p03", "price 0.3", "#d62728")]
    for tag, label, c in groups:
        recs = [r for r in load("loopgate", tag) if "gates" in r]
        if not recs:
            continue
        steps = [r["step"] for r in recs]
        axes[0].plot(steps, [np_mean(r["gates"].get("ptr2@L4", {})) for r in recs],
                     marker="o", ms=3.5, color=c, label=label)
        axes[1].plot(steps, [r["acc"]["4"].get("ptr3", 0) for r in recs],
                     marker="o", ms=3.5, color=c, label=label)
    for ax, t, yl in [(axes[0], "extra loops still executed", "executed fraction (2-hop, L=4)"),
                      (axes[1], "3-hop accuracy at L=4", "accuracy")]:
        ax.set_xlabel("step")
        ax.set_ylabel(yl)
        ax.set_title(t, fontsize=9)
        ax.set_ylim(-0.03, 1.05)
        ax.legend(frameon=False, fontsize=8)
    # curriculum phases: hops 1 / 2 / 3 at 0-30% / 30-60% / 60-100% of steps
    for ax in axes:
        for x0, x1, a in [(0, 3600, 0.05), (3600, 7200, 0.0), (7200, 12000, 0.05)]:
            ax.axvspan(x0, x1, color="grey" if x0 == 0 else "red", alpha=a)
        ax.axvline(3600, color="k", ls=":", lw=0.8)
        ax.axvline(7200, color="k", ls=":", lw=0.8)
    axes[0].text(200, 0.93, "1-hop", fontsize=8)
    axes[0].text(4500, 0.93, "2-hop", fontsize=8)
    axes[0].text(9500, 0.93, "3-hop", fontsize=8)
    fig.suptitle("A compute price applied from step 0 locks the loop shut", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig7_price_locks_depth.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    fig_depth_not_params()
    fig_extra_loops()
    fig_scale_gate_frozen()
    fig_rot_gate_learns()
    fig_skip_saves_compute()
    fig_retrofit()
    fig_price_locks_depth()
    print("\n".join(sorted(os.listdir(OUT))))
