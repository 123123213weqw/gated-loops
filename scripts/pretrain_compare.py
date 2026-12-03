"""Continued-pretraining arms against their control, at equal steps and equal FLOPs.

The pretraining-style runs (run37, run39, run40) train for hours on the mixed
corpus, so every arm is compared with the control it shares a seed and a data
order with, not averaged over seeds with different recipes. A loop arm's final
step (12,207) lies between two of the control's evaluations (12,000 and
12,500), so equal steps is a bracket, and equal FLOPs is the control's last
step (13,950). Paired bootstrap over validation blocks, arm minus control, so
negative means the arm is better.

    python3 scripts/pretrain_compare.py labels            # once, on a server with the cache
    python3 scripts/pretrain_compare.py compare --set p0
    python3 scripts/pretrain_compare.py compare --set gi
    python3 scripts/pretrain_compare.py compare --set r4
    python3 scripts/pretrain_compare.py pooled --set adamw
    python3 scripts/pretrain_compare.py rates
"""

import argparse
import json
import os
import random

SETS = {
    # run37, seed 0: one vector per branch, the same for every input
    "p0": [("control", "p_ctrl_s0"), ("17:21", "p_17_21_s0"), ("2:6", "p_2_6_s0")],
    # run39, seed 0: the vector computed from the hidden state
    "gi": [("control", "p_ctrl_s0"), ("in 17:21", "gi_17_21_s0"), ("in 2:6", "gi_2_6_s0")],
    # run40, seed 1, on the 4090s (Adafactor instead of AdamW)
    "r4": [("control", "r4_ctrl_s1"), ("17:21", "r4_17_21_s1")],
    # the input-dependent gate against the constant one at the same window
    "gc": [("17:21", "p_17_21_s0"), ("in 17:21", "gi_17_21_s0")],
    "gc6": [("2:6", "p_2_6_s0"), ("in 2:6", "gi_2_6_s0")],
    # run41, seeds 0-2 with AdamW under the compiled arithmetic (L40)
    "l0": [("control", "l_ctrl_s0"), ("17:21", "l_17_21_s0")],
    "l1": [("control", "l_ctrl_s1"), ("17:21", "l_17_21_s1")],
    "l2": [("control", "l_ctrl_s2"), ("17:21", "l_17_21_s2")],
    # run42, seed 0 with Adafactor (4090s)
    "a0": [("control", "r4_ctrl_s0"), ("17:21", "r4_17_21_s0")],
    # run44 (AdamW) and run45 (Adafactor) at half and double the rate, seed 1
    "ka5": [("control", "k_ctrl_a5"), ("17:21", "k_17_21_a5")],
    "ka20": [("control", "k_ctrl_a20"), ("17:21", "k_17_21_a20")],
    "dd5": [("control", "r4_ctrl_d5"), ("17:21", "r4_17_21_d5")],
    "dd20": [("control", "r4_ctrl_d20"), ("17:21", "r4_17_21_d20")],
}
DIRS = {"p0": "pretrain1", "gi": "pretrain1", "r4": "rep4090", "gc": "pretrain1", "gc6": "pretrain1",
        "l0": "rep_l40", "l1": "rep_l40", "l2": "rep_l40", "a0": "rep4090",
        "ka5": "lr_l40", "ka20": "lr_l40", "dd5": "rep4090", "dd20": "rep4090"}
# seeds pooled under one recipe: (seed, results subdirectory, control, loop arm)
POOLED = {
    "adamw": [(0, "pretrain1", "p_ctrl_s0", "p_17_21_s0"),
              (1, "rep_l40", "l_ctrl_s1", "l_17_21_s1"), (2, "rep_l40", "l_ctrl_s2", "l_17_21_s2")],
    "adamw_fast": [(0, "rep_l40", "l_ctrl_s0", "l_17_21_s0"),
                   (1, "rep_l40", "l_ctrl_s1", "l_17_21_s1"), (2, "rep_l40", "l_ctrl_s2", "l_17_21_s2")],
    "ada": [(0, "rep4090", "r4_ctrl_s0", "r4_17_21_s0"), (1, "rep4090", "r4_ctrl_s1", "r4_17_21_s1")],
}
# one seed of each rate, for the response curves: (optimizer, lr, directory, control, loop)
RATES = [("AdamW", "2.5e-6", "lr_l40", "k_ctrl_a25", "k_17_21_a25"),
         ("AdamW", "5e-6", "lr_l40", "k_ctrl_a5", "k_17_21_a5"),
         ("AdamW", "1e-5", "rep_l40", "l_ctrl_s1", "l_17_21_s1"),
         ("AdamW", "2e-5", "lr_l40", "k_ctrl_a20", "k_17_21_a20"),
         ("Adafactor", "5e-6", "rep4090", "r4_ctrl_d5", "r4_17_21_d5"),
         ("Adafactor", "1e-5", "rep4090", "r4_ctrl_s1", "r4_17_21_s1"),
         ("Adafactor", "2e-5", "rep4090", "r4_ctrl_d20", "r4_17_21_d20")]
ARM_DIR = {"gi_17_21_s0": "gatein1", "gi_2_6_s0": "gatein1"}


def labels(args):
    """which validation blocks hold maths and which hold web text

    A maths document in this corpus starts with "Question: "; a block counts
    as maths if at least half of its characters are in such documents."""
    import torch
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    obj = torch.load(args.cache)
    ids = obj["ids"] if isinstance(obj, dict) else obj
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    out = []
    for row in ids[:args.blocks]:
        docs = [d for d in tok.decode(row.tolist()).split("<|endoftext|>") if d.strip()]
        chars = [len(d) for d in docs]
        maths = sum(c for d, c in zip(docs, chars) if d.lstrip().startswith("Question: "))
        out.append({"maths_share": round(maths / max(1, sum(chars)), 3),
                    "docs": len(docs), "eos_in_block": int((row == eos).sum())})
    json.dump(out, open(args.out, "w"))
    n = sum(o["maths_share"] >= 0.5 for o in out)
    print(f"{len(out)} blocks, {n} maths, {len(out) - n} web -> {args.out}", flush=True)


def rows(results, d, tag):
    path = os.path.join(results, ARM_DIR.get(tag, d), f"{tag}.jsonl")
    if not os.path.exists(path):
        return []
    return [r for r in map(json.loads, open(path)) if "blocks" in r]


def blocks(rec):
    vals = list(rec["blocks"].values())
    assert len(vals) == 1, "run with --eval_depths 0 so only the trained depth is scored"
    return vals[0]


def boot(d, n=4000):
    rng = random.Random(0)
    N = len(d)
    means = sorted(sum(d[rng.randrange(N)] for _ in range(N)) / N for _ in range(n))
    return sum(d) / N, means[int(0.025 * n)], means[int(0.975 * n)]


def contrast(a, b, idx=None):
    if idx:
        a, b = [a[i] for i in idx], [b[i] for i in idx]
    assert len(a) == len(b)
    return boot([x - y for x, y in zip(a, b)])


def at(recs, step):
    ok = [r for r in recs if r["step"] <= step]
    return ok[-1] if ok else None


def compare(args):
    arms = SETS[args.which]
    runs = {name: rows(args.results, DIRS[args.which], tag) for name, tag in arms}
    for name, tag in arms:
        assert runs[name], f"no log for {tag}"
    lab = json.load(open(args.labels)) if args.labels else None
    web = [i for i, o in enumerate(lab) if o["maths_share"] < 0.5] if lab else None
    maths = [i for i, o in enumerate(lab) if o["maths_share"] >= 0.5] if lab else None
    ctrl = arms[0][0]
    final = {name: blocks(runs[name][-1]) for name, _ in arms}
    print(f"\n=== {args.which}: {len(final[ctrl])} validation blocks")
    print(f"{'arm':9s}{'final step':>11s}{'loss':>9s}{'gate':>16s}   {'vs control, paired over blocks':s}")
    for name, _ in arms:
        b = final[name]
        rec = runs[name][-1]
        g = rec.get("gate")
        gs = f"{g['min']:.4f}-{g['max']:.4f}" if g else ""
        if name == ctrl:
            print(f"{name:9s}{rec['step']:>11d}{sum(b) / len(b):9.4f}{gs:>16s}")
            continue
        last = rec["step"]
        c0 = at(runs[ctrl], last)
        later = [r for r in runs[ctrl] if r["step"] > last]
        print(f"{name:9s}{last:>11d}{sum(b) / len(b):9.4f}{gs:>16s}")
        if c0["step"] != last:
            print(f"{'':9s}  equal steps is a bracket: control@{c0['step']} "
                  + (f"and @{later[0]['step']}" if later else "(no later eval)"))
        pairs = [(f"equal steps, {ctrl}@{c0['step']}", blocks(c0))]
        if later and runs[ctrl][-1]["step"] > last:
            pairs.append((f"equal steps, {ctrl}@{later[0]['step']}", blocks(later[0])))
            pairs.append((f"equal FLOPs, {ctrl}@{runs[ctrl][-1]['step']}", final[ctrl]))
        for title, cb in pairs:
            m, lo, hi = contrast(b, cb)
            print(f"{'':9s}  {title:32s} {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        if lab and len(pairs) > 1:
            for part, idx in (("web", web), ("maths", maths)):
                ms = [contrast(b, cb, idx)[0] for _, cb in (pairs[0], pairs[-1])]
                m, lo, hi = contrast(b, pairs[-1][1], idx)
                print(f"{'':9s}  {part:5s} n={len(idx):3d}  equal steps {ms[0]:+.4f}   "
                      f"equal FLOPs {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    # the whole trajectory, where the difference between the arms appears
    steps = sorted(set(r["step"] for r in runs[ctrl]) & set(r["step"] for name in runs for r in runs[name]))
    print("\npaired difference at each evaluation, arm minus control (negative is better):")
    print(f"{'step':>6s}" + "".join(f"{name:>22s}" for name, _ in arms[1:]))
    for s in steps:
        cells = []
        for name, _ in arms[1:]:
            r = next((r for r in runs[name] if r["step"] == s), None)
            c = next((r for r in runs[ctrl] if r["step"] == s), None)
            if r is None or c is None:
                cells.append(f"{'--':>22s}")
                continue
            m, lo, hi = contrast(blocks(r), blocks(c))
            cells.append(f"{m:+.4f} [{lo:+.4f},{hi:+.4f}]")
        print(f"{s:>6d}" + "".join(cells))


def planned(results, d, tag):
    """the --steps a run was launched with, from the first line of its log"""
    with open(os.path.join(results, ARM_DIR.get(tag, d), f"{tag}.jsonl")) as f:
        return json.loads(f.readline())["config"]["steps"]


def pooled(args):
    """the same contrast on every seed of one recipe, then across seeds

    The interval on one seed covers which validation blocks were scored, not
    which blocks were trained on; the spread across seeds is the other half of
    the uncertainty, and for effects of this size the larger one."""
    groups = [("equal steps, control@12000", lambda c, last: at(c, last)),
              ("equal steps, control@12500", lambda c, last: next(
                  (r for r in c if r["step"] > last), None)),
              ("equal FLOPs, control final", lambda c, last: c[-1])]
    print(f"\n=== {args.which}: loop minus control on every finished seed")
    for title, pick_ in groups:
        per, excl = [], 0
        for seed, d, ctag, ltag in POOLED[args.which]:
            c, l = rows(args.results, d, ctag), rows(args.results, d, ltag)
            if not c or not l:
                continue
            if l[-1]["step"] < planned(args.results, d, ltag) or c[-1]["step"] < planned(args.results, d, ctag):
                continue                      # still running
            rec = pick_(c, l[-1]["step"])
            if rec is None:
                continue
            m, lo, hi = contrast(blocks(l[-1]), blocks(rec))
            per.append((seed, m, lo, hi))
            excl += lo * hi > 0
        if not per:
            continue
        mu = sum(p[1] for p in per) / len(per)
        sd = (sum((p[1] - mu) ** 2 for p in per) / max(1, len(per) - 1)) ** 0.5
        print(f"{title:28s} " + "  ".join(f"s{s} {m:+.4f} [{lo:+.4f},{hi:+.4f}]" for s, m, lo, hi in per)
              + f"   mean {mu:+.4f} sd {sd:.4f}   {excl}/{len(per)} exclude 0")


def finished(results, d, tag):
    """the log of a run that reached its last step, else none"""
    rs = rows(results, d, tag)
    if rs and rs[-1]["step"] >= planned(results, d, tag):
        return rs
    return None


def rates(args):
    """the loop contrast at each rate of each optimizer, one seed per cell

    Final loss of each arm, then loop minus control at equal steps (control at
    12,000, the loop's last multiple of 500) and at equal FLOPs."""
    print(f"\n=== response to the learning rate, seed 1 (AdamW at 1e-5 is seed 1 of run41)")
    print(f"{'optimizer':9s}{'lr':>6s}{'control':>9s}{'loop':>9s}{'equal steps':>26s}{'equal FLOPs':>26s}")
    for opt, lr, d, ctag, ltag in RATES:
        c, l = finished(args.results, d, ctag), finished(args.results, d, ltag)
        if not c or not l:
            print(f"{opt:9s}{lr:>6s}{'--':>9s}{'--':>9s}   (running)")
            continue
        cb, lb = blocks(c[-1]), blocks(l[-1])
        s, f = contrast(lb, blocks(at(c, l[-1]["step"]))), contrast(lb, cb)
        gate = l[-1].get("gate")
        print(f"{opt:9s}{lr:>6s}{sum(cb) / len(cb):9.4f}{sum(lb) / len(lb):9.4f}"
              f"{s[0]:+10.4f} [{s[1]:+.4f},{s[2]:+.4f}]"
              f"{f[0]:+10.4f} [{f[1]:+.4f},{f[2]:+.4f}]"
              + (f"   gate {gate['min']:.4f}-{gate['max']:.4f}" if gate else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["labels", "compare", "pooled", "rates"])
    ap.add_argument("--cache", default="/data/wangyue/runs/cache/cache_mix_valid_512.pt")
    ap.add_argument("--tokenizer", default="/data/wangyue/models/loopgate_qwen3-1.7b")
    ap.add_argument("--blocks", type=int, default=256)
    ap.add_argument("--out", default="results/pretrain1/block_labels.json")
    ap.add_argument("--results", default="results")
    ap.add_argument("--labels", default="results/pretrain1/block_labels.json")
    ap.add_argument("--set", dest="which", default="p0", choices=sorted(SETS) + sorted(POOLED))
    args = ap.parse_args()
    {"labels": labels, "compare": compare, "pooled": pooled, "rates": rates}[args.stage](args)


if __name__ == "__main__":
    main()
