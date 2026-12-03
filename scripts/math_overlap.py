"""Do the problems scored by scratch_eval.py appear in the training pool?

The from-scratch runs of scratch_lm.py train on OpenMathInstruct-2's GSM8K
half and orca-math, and are scored on the GSM8K test set and on problems
math_pool.py held out. The split is by problem, so the held-out problems are
out of the pool by construction; the test set was never checked against it.
This compares the question texts after normalisation: case and whitespace
folded, and then everything but letters and digits removed.

    python3 scripts/math_overlap.py
"""

import argparse
import collections
import glob
import json
import re

import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/data/wangyue/datasets/openmath2/data")
ap.add_argument("--orca", default="/data/wangyue/datasets/math/orca.parquet")
ap.add_argument("--gsm8k_test", default="/data/wangyue/datasets/gsm8k/test.parquet")
ap.add_argument("--sources", default="augmented_gsm8k,gsm8k")
ap.add_argument("--extra", default="", help="further jsonl files of {prompt, answer} to check, as ood_problems.py writes them")
args = ap.parse_args()


def norm(q):
    return re.sub(r"\s+", " ", q.strip().lower())


def loose(q):
    return re.sub(r"[^a-z0-9]", "", norm(q))


train = set()
sources = set(args.sources.split(","))
for f in sorted(glob.glob(f"{args.data}/*.parquet")):
    for r in pq.read_table(f, columns=["problem", "problem_source"]).to_pylist():
        if r["problem_source"] in sources:
            train.add(norm(r["problem"]))
n_omi = len(train)
for r in pq.read_table(args.orca, columns=["question"]).to_pylist():
    train.add(norm(r["question"]))
train = {q for q in train if q}
loose_train = collections.defaultdict(list)
for q in train:
    loose_train[loose(q)].append(q)

test = [norm(r["question"]) for r in pq.read_table(args.gsm8k_test).to_pylist()]
exact = [q for q in test if q in train]
loose_hits = [(q, loose_train[loose(q)]) for q in test if loose(q) in loose_train and q not in train]
print(f"{n_omi} GSM8K-style problems from OpenMathInstruct-2, {len(train)} distinct questions in the pool "
      f"with orca-math; {len(test)} test problems")
print(f"identical after folding case and whitespace: {len(exact)}")
print(f"identical once punctuation is dropped too, and not already counted: {len(loose_hits)}")
for q, hits in loose_hits[:5]:
    print("  test:", q[:110])
    print("  pool:", hits[0][:110])

for path in filter(None, args.extra.split(",")):
    qs = []
    for line in open(path):
        o = json.loads(line)
        assert o["prompt"].startswith("Problem:\n") and o["prompt"].endswith("\n\nSolution:\n"), o["prompt"][:40]
        qs.append(norm(o["prompt"][len("Problem:\n"):-len("\n\nSolution:\n")]))
    e = sum(q in train for q in qs)
    l = sum(q not in train and loose(q) in loose_train for q in qs)
    print(f"{path.split('/')[-1]}: {len(qs)} problems; identical to a pool question after folding case and whitespace: {e}; "
          f"once punctuation is dropped too: {l}")
