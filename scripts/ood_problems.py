"""Problem sets the from-scratch runs did not train on: GSM-Plus, SVAMP and ASDiv.

GSM8K's test set is the same kind of problem as the training pool, and at 1,319
problems it cannot resolve a difference of two points. These are three other
collections, written in the format of math_pool.py's gsm8k_test.jsonl so that
scratch_eval.py can score them:

    {"prompt": "Problem:\\n...\\n\\nSolution:\\n", "answer": "13", "type": "digit expansion"}

GSM-Plus takes each GSM8K test problem and perturbs it eight ways; the 1,319
whose answer is "None", the unanswerable ones, are left out, as are the few
whose answer is a fraction. SVAMP is two JSON
files, its train and test splits (Body, Question, Answer as a number). ASDiv's
validation split is a parquet file (body, question, answer as "9 (apples)").
Problems whose answer is not one plain number are left out.

SVAMP's and ASDiv's questions are compared with the training pool's, the way
math_overlap.py compares GSM8K's, and each record carries "seen": whether its
question is in the pool. Most of them are: orca-math holds both collections.

    python3 scripts/ood_problems.py --out /data/wangyue/runs/math_scratch
"""

import argparse
import glob
import json
import re

import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--gsmplus", default="/data/wangyue/datasets/ood/gsmplus_test.jsonl")
ap.add_argument("--svamp", default="/data/wangyue/datasets/ood/svamp_test.json,/data/wangyue/datasets/ood/svamp_train.json",
                help="the models never trained on SVAMP as such, so its train split is like its test split")
ap.add_argument("--asdiv", default="/data/wangyue/datasets/ood/asdiv_validation.parquet")
ap.add_argument("--data", default="/data/wangyue/datasets/openmath2/data", help="OpenMathInstruct-2, for the pool's questions")
ap.add_argument("--orca", default="/data/wangyue/datasets/math/orca.parquet", help="orca-math, for the pool's questions")
ap.add_argument("--out", default="/data/wangyue/runs/math_scratch")
args = ap.parse_args()

PROMPT = "Problem:\n{}\n\nSolution:\n"
PLAIN = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*(?:\(.*\))?\s*$")


def num(x):
    """a number written the way math_pool.py writes GSM8K's answers: no .0, no thousands separators"""
    f = float(x)
    return str(int(f)) if f == int(f) else repr(f)


def key(q):
    return re.sub(r"[^a-z0-9]", "", q.lower())


def write(name, records):
    with open(f"{args.out}/{name}.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    seen = sum(r.get("seen", False) for r in records)
    print(f"{name}: {len(records)} problems" + (f", {seen} of them in the training pool" if "seen" in records[0] else ""))


# every question of the pool, as the key that ignores punctuation
pool = set()
for f in sorted(glob.glob(f"{args.data}/*.parquet")):
    for r in pq.read_table(f, columns=["problem", "problem_source"]).to_pylist():
        if r["problem_source"] in ("augmented_gsm8k", "gsm8k"):
            pool.add(key(r["problem"]))
for r in pq.read_table(args.orca, columns=["question"]).to_pylist():
    pool.add(key(r["question"]))
print(f"pool: {len(pool)} distinct questions")

records = []
for line in open(args.gsmplus):
    r = json.loads(line)
    m = PLAIN.match(str(r["answer"]).strip())
    if not m:                      # the unanswerable ones, whose answer is "None", and a few fractions
        continue
    records.append({"prompt": PROMPT.format(r["question"].strip()), "answer": num(m.group(1)),
                    "type": r["perturbation_type"]})
write("gsmplus", records)

records = []
for path in filter(None, args.svamp.split(",")):
    for r in json.load(open(path)):
        q = f"{r['Body'].strip()} {r['Question'].strip()}"
        records.append({"prompt": PROMPT.format(q), "answer": num(r["Answer"]), "type": r.get("Type", ""),
                        "seen": key(q) in pool})
write("svamp", records)

records = []
for r in pq.read_table(args.asdiv).to_pylist():
    m = PLAIN.match(str(r["answer"]).strip())
    if not m:
        continue
    q = f"{str(r['body']).strip()} {str(r['question']).strip()}"
    records.append({"prompt": PROMPT.format(q), "answer": num(m.group(1)), "type": r.get("solution_type", ""),
                    "seen": key(q) in pool})
write("asdiv", records)
