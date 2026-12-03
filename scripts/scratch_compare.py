"""The from-scratch arms against each other: loss on held-out solutions, and answers.

Every arm of scratch_lm.py is read at its last step for each seed. The loss is
the mean over the solution tokens of the held-out problems, paired over
problems within a seed; the answers are those scratch_eval.py scored on the
GSM8K test set, paired over problems. Mean and sd are over seeds. Loss of the
first named minus the second, so negative is better; accuracy likewise, where
positive is better.

    python3 scripts/scratch_compare.py --results results/math_scratch
"""

import argparse
import json
import os
import random

# name, tag prefix, parameters in the body in millions, passes per token
GROUPS = {
    "main": (
        [("dense-24", "dense24_s", 84.9, 24), ("dense-12", "dense12_s", 42.5, 12), ("loop-12x2", "loop12_s", 42.5, 24),
         ("mid-12", "mid12_s", 42.5, 20), ("adjacent-12x2", "adj12_s", 42.5, 24)],
        [("loop-12x2", "dense-12"), ("mid-12", "dense-12"), ("adjacent-12x2", "dense-12"),
         ("loop-12x2", "dense-24"), ("mid-12", "dense-24"), ("adjacent-12x2", "dense-24"),
         ("dense-12", "dense-24"), ("mid-12", "loop-12x2"), ("adjacent-12x2", "loop-12x2")]),
    # more sharing at 24 passes; the loop with unique entry and exit layers pushed further; dense references
    "deep": (
        [("dense-24", "dense24_s", 84.9, 24), ("dense-20", "dense20_s", 70.7, 20), ("dense-16", "dense16_s", 56.6, 16),
         ("dense-12", "dense12_s", 42.5, 12), ("mid-12", "mid12_s", 42.5, 20), ("mid-12x3", "mid12x3_s", 42.5, 28),
         ("mid-1-12x2", "mid1_12_s", 42.5, 22), ("mid-4-12x2", "mid4_12_s", 42.5, 16),
         ("loop-12x2", "loop12_s", 42.5, 24), ("dense-8", "dense8_s", 28.3, 8), ("loop-8x3", "loop8x3_s", 28.3, 24),
         ("dense-6", "dense6_s", 21.2, 6), ("loop-6x4", "loop6x4_s", 21.2, 24),
         ("dense-12, 48k steps", "dense12_48k_s", 42.5, 12)],
        [("mid-12x3", "mid-12"), ("mid-12x3", "dense-24"), ("mid-1-12x2", "mid-12"), ("mid-4-12x2", "mid-12"),
         ("loop-8x3", "dense-8"), ("loop-8x3", "dense-12"), ("loop-6x4", "dense-6"), ("loop-6x4", "dense-8"),
         ("dense-12, 48k steps", "loop-12x2"), ("dense-20", "mid-12x3"), ("dense-20", "mid-12"),
         ("dense-16", "mid-4-12x2"), ("dense-16", "loop-8x3")]),
    # the equal-parameter comparison at half and at double the rate, against the runs at 1e-3
    "lr": (
        [("dense-12 1e-3", "dense12_s", 42.5, 12), ("loop-12x2 1e-3", "loop12_s", 42.5, 24),
         ("dense-12 5e-4", "dense12_l5_s", 42.5, 12), ("loop-12x2 5e-4", "loop12_l5_s", 42.5, 24),
         ("dense-12 2e-3", "dense12_l20_s", 42.5, 12), ("loop-12x2 2e-3", "loop12_l20_s", 42.5, 24)],
        [("loop-12x2 5e-4", "dense-12 5e-4"), ("loop-12x2 2e-3", "dense-12 2e-3"),
         ("dense-12 5e-4", "dense-12 1e-3"), ("dense-12 2e-3", "dense-12 1e-3"),
         ("loop-12x2 5e-4", "loop-12x2 1e-3"), ("loop-12x2 2e-3", "loop-12x2 1e-3")]),
}
ARMS, CONTRASTS = GROUPS["main"]


def mcnemar(first, second):
    """the discordant pairs and the exact two-sided p of a paired accuracy comparison

    b counts the problems the first arm gets right and the second wrong, c the
    other way round; under the null b is binomial(b + c, 1/2)."""
    from math import comb

    b = sum(1 for x, y in zip(first, second) if x and not y)
    c = sum(1 for x, y in zip(first, second) if y and not x)
    if b + c == 0:
        return "  [0/0]"
    k = min(b, c)
    p = 2 * sum(comb(b + c, i) for i in range(k + 1)) / 2 ** (b + c)
    return f"  [{b}/{c} p={min(1.0, p):.3f}]"


def boot(d, n=4000, groups=None):
    """paired bootstrap over problems, or over clusters of them when groups is given

    Problems that come from one template are not independent: GSM-Symbolic's
    fifty renumberings of a question are fifty chances to fail the same way.
    Resampling templates rather than problems is what makes an interval on
    that set honest."""
    rng = random.Random(0)
    if groups is None:
        N = len(d)
        means = sorted(sum(d[rng.randrange(N)] for _ in range(N)) / N for _ in range(n))
    else:
        by = {}
        for g, v in zip(groups, d):
            by.setdefault(g, []).append(v)
        keys = list(by)
        means = []
        for _ in range(n):
            pick = [by[keys[rng.randrange(len(keys))]] for _ in keys]
            flat = [v for c in pick for v in c]
            means.append(sum(flat) / len(flat))
        means.sort()
    return sum(d) / len(d), means[int(0.025 * n)], means[int(0.975 * n)]


def rows(results, tag):
    p = os.path.join(results, f"{tag}.jsonl")
    if not os.path.exists(p):
        return []
    return [r for r in map(json.loads, open(p)) if "samples" in r]


def planned(results, tag):
    p = os.path.join(results, f"{tag}.jsonl")
    with open(p) as f:
        return json.loads(f.readline())["config"]["steps"]


def main():
    global ARMS, CONTRASTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/math_scratch")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--bench", default="gsm8k_test", help="which scored problem file to read")
    ap.add_argument("--trace", nargs=2, metavar=("TAG", "TAG"), help="also print this contrast at every evaluation step, by tag prefix")
    ap.add_argument("--group", default="main", choices=sorted(GROUPS), help="which arms to compare")
    ap.add_argument("--cluster", default="", help="bootstrap over this field of problems/<bench>.jsonl instead of over problems")
    ap.add_argument("--only_unseen", action="store_true",
                    help="score only the problems of the file that are not in the training pool (problems/<bench>.jsonl has a seen field)")
    ap.add_argument("--type", default="", help="score only the problems of one type (the type field of problems/<bench>.jsonl)")
    args = ap.parse_args()
    ARMS, CONTRASTS = GROUPS[args.group]
    res = args.results
    loss, acc, okv, done = {}, {}, {}, {}
    keep = None          # which problems of the scored file count, when a subset is asked for
    clusters = None
    if args.cluster:
        probs = [json.loads(l) for l in open(os.path.join(res, "problems", f"{args.bench}.jsonl"))]
        clusters = [p[args.cluster] for p in probs]
    if args.only_unseen or args.type:
        probs = [json.loads(l) for l in open(os.path.join(res, "problems", f"{args.bench}.jsonl"))]
        keep = [(not p.get("seen", False) or not args.only_unseen) and (p.get("type") == args.type or not args.type)
                for p in probs]
    print(f"{'arm':22s}{'params':>7s}{'passes':>7s}" + "".join(f"{'seed' + str(s):>22s}" for s in args.seeds) + f"{'mean':>16s}")
    for name, tag, params, passes in ARMS:
        cells, ls, acls = [], [], []
        for s in args.seeds:
            t = f"{tag}{s}"
            rs = rows(res, t)
            if not rs or rs[-1]["step"] < planned(res, t):
                cells.append(f"{'running':>22s}")
                continue
            sp = rs[-1]["samples"]
            done[t] = sp
            ev = os.path.join(res, "eval", f"{t}.{args.bench}.score.json")
            if os.path.exists(ev):
                e = json.load(open(ev))
                acc[t] = e["acc"]
                okv[t] = [json.loads(l)["ok"] for l in open(os.path.join(res, "eval", f"{t}.{args.bench}.jsonl"))]
                if keep:
                    assert len(keep) == len(okv[t]), "the score file and the problem file differ in length"
                    okv[t] = [x for x, k in zip(okv[t], keep) if k]
                    acc[t] = sum(okv[t]) / max(1, len(okv[t]))
                cells.append(f"{sum(sp) / len(sp):9.4f}  {acc[t]:.3f} ({e['capped']:3d})".rjust(22))
                acls.append(e["acc"])
            else:
                cells.append(f"{sum(sp) / len(sp):9.4f}  {'--':>9s}".rjust(22))
            ls.append(sum(sp) / len(sp))
        m = f"{sum(ls) / len(ls):9.4f}  {sum(acls) / len(acls):.3f}" if ls and len(acls) == len(ls) else ""
        print(f"{name:22s}{params:6.1f}M{passes:>7d}" + "".join(cells) + m.rjust(16))

    tags = {name: tag for name, tag, _, _ in ARMS}
    for what, title in (("loss", "loss on held-out solutions, first minus second (negative is better)"),
                        ("acc", f"accuracy on {args.bench}, first minus second (positive is better)")):
        print(f"\n{title}:")
        for a, b in CONTRASTS:
            ta, tb = tags[a], tags[b]
            per = []          # (seed, mean, low, high), for the seeds in which both arms have finished
            for s in args.seeds:
                if what == "loss":
                    if f"{ta}{s}" in done and f"{tb}{s}" in done:
                        per.append((s,) + boot([x - y for x, y in zip(done[f"{ta}{s}"], done[f"{tb}{s}"])]))
                elif f"{ta}{s}" in okv and f"{tb}{s}" in okv:
                    per.append((s,) + boot([x - y for x, y in zip(okv[f"{ta}{s}"], okv[f"{tb}{s}"])], groups=clusters))
            if not per:
                continue
            mu = sum(p[1] for p in per) / len(per)
            sd = (sum((p[1] - mu) ** 2 for p in per) / max(1, len(per) - 1)) ** 0.5
            excl = sum(p[2] * p[3] > 0 for p in per)
            w, p_ = (".4f", ".4f") if what == "loss" else (".3f", ".3f")
            cells = [f"s{i} {m:+{w}} [{lo:+{w}},{hi:+{w}}]" + (mcnemar(okv[f"{ta}{i}"], okv[f"{tb}{i}"]) if what == "acc" else "")
                     for i, m, lo, hi in per]
            print(f"  {a:22s} minus {b:22s} " + "  ".join(cells)
                  + f"   mean {mu:+{p_}} sd {sd:{p_}}   {excl}/{len(per)} exclude 0")

    if args.trace:
        ta, tb = (tags[t] if t in tags else t for t in args.trace)
        print(f"\n{ta} minus {tb} on held-out solutions at every evaluation, by seed "
              f"(positive: {ta} worse):")
        logs = {f"{t}{k}": {r["step"]: r["samples"] for r in rows(res, f"{t}{k}")} for t in (ta, tb) for k in args.seeds}
        common = set.intersection(*(set(v) for v in logs.values()))
        for s in sorted(common):
            vals = [sum(p - q for p, q in zip(logs[f"{ta}{k}"][s], logs[f"{tb}{k}"][s])) / len(logs[f"{ta}{k}"][s])
                    for k in args.seeds]
            print(f"  step {s:>6d}  mean {sum(vals) / len(vals):+.4f}   " + "  ".join(f"{v:+.4f}" for v in vals))


if __name__ == "__main__":
    main()
