"""Compare the window arms on code: trace loss paired by trace, pass@1 paired by problem.

Reads what run36.sh leaves in results/code2:
  base_<bench>/raw_score.json          the base model, code-only mode, greedy
  exp/val/<tag>.jsonl                  per-trace held-out loss at every validation step
  exp/eval/<tag>_<bench>/raw_score.json    per-problem pass/fail on HumanEval and MBPP

Equal steps: every arm at step 400. Equal FLOPs: a loop at step 350 against the
dense arm at step 400 (350 x 32 = 400 x 28 passes). Loss and pass rate of the
first named minus the second, so for the loss positive is worse.

    python3 scripts/code_compare.py --dir results/code2
"""

import argparse
import json
import os
import random
import statistics as st

ARMS = [("dense", "k_dense"), ("2:6", "k_2_6"), ("5:9", "k_5_9"), ("9:13", "k_9_13"), ("17:21", "k_17_21")]
TAG = dict(ARMS)
AT = {"flops": {"dense": 400, "loop": 350}, "steps": {"dense": 400, "loop": 400}}
BENCHES = ("humaneval", "mbpp")


def kind(name):
    return "dense" if name == "dense" else "loop"


def boot(d, n=4000):
    rng = random.Random(0)
    N = len(d)
    means = sorted(sum(d[rng.randrange(N)] for _ in range(N)) / N for _ in range(n))
    return sum(d) / N, means[int(0.025 * n)], means[int(0.975 * n)]


def spread(out):
    mu = st.mean(o[0] for o in out)
    sd = (sum((o[0] - mu) ** 2 for o in out) / max(1, len(out) - 1)) ** 0.5
    return mu, sd


def line(name, ref, out, nd=4):
    mu, sd = spread(out)
    return (f"  {name:5s} - {ref:5s} " + " ".join(f"{m:+.{nd}f}[{lo:+.{nd}f},{hi:+.{nd}f}]" for m, lo, hi in out)
            + f"   mean {mu:+.{nd}f} sd {sd:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/code2")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1])
    args = ap.parse_args()
    d, seeds = args.dir, args.seeds

    loss = {}
    for n, t in ARMS:
        for s in seeds:
            p = os.path.join(d, "exp", "val", f"{t}_s{s}.jsonl")
            loss[(n, s)] = {r["step"]: r["per"] for r in map(json.loads, open(p))} if os.path.exists(p) else {}
    common = None
    for v in loss.values():
        if v:
            common = set(v) if common is None else common & set(v)
    print("held-out trace loss (whole problems held out), mean over seeds")
    print(f"{'step':>6s} " + " ".join(f"{n:>8s}" for n, _ in ARMS))
    for k in sorted(common or []):
        print(f"{k:6d} " + " ".join(f"{st.mean(st.mean(loss[(n, s)][k]) for s in seeds):8.4f}" for n, _ in ARMS))
    for title in ("flops", "steps"):
        print(f"\n=== equal {title}: paired over held-out traces, first named minus second (positive = first is worse)")
        for ref in ("dense", "2:6"):
            for n, _ in ARMS:
                out = []
                for s in seeds:
                    a = loss[(n, s)].get(AT[title][kind(n)])
                    b = loss[(ref, s)].get(AT[title][kind(ref)])
                    if a is not None and b is not None:
                        out.append(boot([x - y for x, y in zip(a, b)]))
                if out and n != ref:
                    print(line(n, ref, out))

    base = {b: json.load(open(os.path.join(d, f"base_{b}", "raw_score.json"))) for b in BENCHES}
    sc = {}
    for b in BENCHES:
        for n, t in ARMS:
            for s in seeds:
                for step in sorted({400} if n == "dense" else {350, 400}):
                    p = os.path.join(d, "exp", "eval", f"{t}_s{s}_s{step}_{b}", "raw_score.json")
                    sc[(b, n, s, step)] = json.load(open(p))["ok"]["320"] if os.path.exists(p) else None
    for b in BENCHES:
        r = base[b]
        print(f"\n=== {b.upper()}: pass@1, greedy, code only, {r['n']} problems")
        print(f"  base (no fine-tuning)   {r['pass@1']:.4f}   tokens {r['mean_tokens']:.0f}")
        for n, _ in ARMS:
            for step in sorted({400} if n == "dense" else {350, 400}):
                v = [sc[(b, n, s, step)] for s in seeds if sc.get((b, n, s, step))]
                if v:
                    print(f"  {n:5s} step {step}        {st.mean(sum(x) / len(x) for x in v):.4f}"
                          f"   (seeds " + " ".join(f"{sum(x) / len(x):.3f}" for x in v) + ")")
        print(f"  paired over problems, mean of {len(seeds)} seeds:")
        for title in ("flops", "steps"):
            for ref in ("dense", "2:6"):
                for n, _ in ARMS:
                    if n == ref:
                        continue
                    out = []
                    for s in seeds:
                        a, c = sc.get((b, n, s, AT[title][kind(n)])), sc.get((b, ref, s, AT[title][kind(ref)]))
                        if a is not None and c is not None:
                            out.append(boot([x - y for x, y in zip(a, c)]))
                    if out:
                        print(f"  equal {title:5s}:" + line(n, ref, out, 3))
        out = []
        for s in seeds:
            a = sc.get((b, "dense", s, 400))
            if a is not None:
                out.append(boot([x - y for x, y in zip(a, base[b]["ok"])]))
        if out:
            print(f"  fine-tuning itself:" + line("dense", "base", out, 3))


if __name__ == "__main__":
    main()
