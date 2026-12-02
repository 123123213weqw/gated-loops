"""Compare the window arms on GSM8K: trace loss paired by trace, accuracy paired by problem.

Reads what run35.sh leaves in results/gsm8k3:
  val/<tag>.jsonl        per-trace held-out loss at every validation step
  think_results.jsonl    one summary record per run
  eval/<ckpt>_score.json per-problem correctness on the whole test set (vLLM)

Two readings. Equal steps: both arms at step 400. Equal FLOPs: a loop at step
350 against the dense arm at step 400 (350 x 32 = 400 x 28 passes). Loss of the
first named minus the second, so positive means the first is worse.

    python3 scripts/math_compare.py --dir results/gsm8k3
"""

import argparse
import json
import os
import random
import statistics as st

ARMS = [("dense", "m_dense"), ("2:6", "m_2_6"), ("5:9", "m_5_9"), ("9:13", "m_9_13"), ("17:21", "m_17_21")]
# the step of each arm at equal FLOPs and at equal steps
AT = {"flops": {"dense": 400, "loop": 350}, "steps": {"dense": 400, "loop": 400}}


def boot(d, n=4000):
    rng = random.Random(0)
    N = len(d)
    means = sorted(sum(d[rng.randrange(N)] for _ in range(N)) / N for _ in range(n))
    return sum(d) / N, means[int(0.025 * n)], means[int(0.975 * n)]


def per_trace(d, tag, seed):
    path = os.path.join(d, "val", f"{tag}_s{seed}.jsonl")
    if not os.path.exists(path):
        return {}
    return {r["step"]: r["per"] for r in map(json.loads, open(path))}


def correct(d, name):
    path = os.path.join(d, "eval", f"{name}_score.json")
    return json.load(open(path)) if os.path.exists(path) else None


def kind(name):
    return "dense" if name == "dense" else "loop"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/gsm8k3")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1])
    args = ap.parse_args()
    d, seeds = args.dir, args.seeds
    loss = {(n, s): per_trace(d, t, s) for n, t in ARMS for s in seeds}

    common = None
    for v in loss.values():
        if v:
            common = set(v) if common is None else common & set(v)
    steps = sorted(common or [])
    TAG = dict(ARMS)
    print("held-out trace loss, mean over seeds")
    print(f"{'step':>6s} " + " ".join(f"{n:>8s}" for n, _ in ARMS))
    for k in steps:
        cells = []
        for n, _ in ARMS:
            v = [st.mean(loss[(n, s)][k]) for s in seeds if k in loss[(n, s)]]
            cells.append(f"{st.mean(v):8.4f}" if len(v) == len(seeds) else f"{'--':>8s}")
        print(f"{k:6d} " + " ".join(cells))

    for title in ("flops", "steps"):
        print(f"\n=== equal {title}: paired over 500 traces, first named minus second (positive = first is worse)")
        for ref in ("dense", "2:6"):
            for n, _ in ARMS:
                if n == ref:
                    continue
                out = []
                for s in seeds:
                    a, b = loss[(n, s)].get(AT[title][kind(n)]), loss[(ref, s)].get(AT[title][kind(ref)])
                    if a is None or b is None:
                        continue
                    out.append(boot([x - y for x, y in zip(a, b)]))
                if out:
                    mu = st.mean(o[0] for o in out)
                    sd = (sum((o[0] - mu) ** 2 for o in out) / max(1, len(out) - 1)) ** 0.5
                    print(f"  {n:5s} - {ref:5s} " + " ".join(f"{m:+.4f}[{lo:+.4f},{hi:+.4f}]" for m, lo, hi in out)
                          + f"   mean {mu:+.4f} sd {sd:.4f}")

    # every checkpoint decoded once to the largest cap and scored at each of them
    sc = {}
    for n, t in ARMS:
        for s in seeds:
            for step in sorted({400} if n == "dense" else {350, 400}):
                sc[f"{t}_s{s}_s{step}"] = correct(d, f"{t}_s{s}_s{step}")
    sc["base"] = correct(d, "base")
    caps = sorted(sc["base"]["acc"], key=int) if sc.get("base") else []
    for r in sc.values():
        if r:
            caps = sorted(set(caps) | set(r["acc"]), key=int)
    print("\n=== GSM8K test set, 1319 problems, greedy, decoded with vLLM to the largest cap and scored at each")
    for k in caps:
        print(f"\n-- cap {k} tokens: accuracy (problems cut off at the cap count as wrong)")
        print(f"{'checkpoint':22s} {'acc':>7s} {'tokens':>7s} {'capped':>7s}")
        if sc.get("base"):
            r = sc["base"]
            print(f"{'base (no fine-tuning)':22s} {r['acc'][k]:7.4f} {r['mean_tokens'][k]:7.0f} {r['capped'][k]:7d}")
        for name, r in sc.items():
            if name != "base" and r:
                print(f"{name:22s} {r['acc'][k]:7.4f} {r['mean_tokens'][k]:7.0f} {r['capped'][k]:7d}")
    for k in caps:
        for title in ("flops", "steps"):
            print(f"\naccuracy at cap {k}, equal {title}: paired over problems, first named minus second")
            for ref in ("dense", "2:6"):
                for n, _ in ARMS:
                    if n == ref:
                        continue
                    out = []
                    for s in seeds:
                        a = sc.get(f"{TAG[n]}_s{s}_s{AT[title][kind(n)]}")
                        b = sc.get(f"{TAG[ref]}_s{s}_s{AT[title][kind(ref)]}")
                        if a is None or b is None:
                            continue
                        out.append(boot([x - y for x, y in zip(a["ok"][k], b["ok"][k])]))
                    if out:
                        mu = st.mean(o[0] for o in out)
                        print(f"  {n:5s} - {ref:5s} " + " ".join(f"{m:+.3f}[{lo:+.3f},{hi:+.3f}]" for m, lo, hi in out)
                              + f"   mean {mu:+.3f}")

if __name__ == "__main__":
    main()
