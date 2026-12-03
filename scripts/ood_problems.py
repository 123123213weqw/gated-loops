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
ap.add_argument("--gsmsym", default="/data/wangyue/datasets/ood/gsmsym_main.jsonl,/data/wangyue/datasets/ood/gsmsym_p1.jsonl,/data/wangyue/datasets/ood/gsmsym_p2.jsonl",
                help="GSM-Symbolic: the same templates as GSM8K's test problems with new numbers (main), a clause added (p1), "
                     "and a sentence of irrelevant detail (p2)")
ap.add_argument("--gsm1k", default="/data/wangyue/datasets/ood/gsm1k_test.arrow")
ap.add_argument("--math", default="/data/wangyue/datasets/ood/math_*.parquet")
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

records, with_solution = [], []
for line in open(args.gsmplus):
    r = json.loads(line)
    m = PLAIN.match(str(r["answer"]).strip())
    if not m:                      # the unanswerable ones, whose answer is "None", and a few fractions
        continue
    rec = {"prompt": PROMPT.format(r["question"].strip()), "answer": num(m.group(1)),
           "type": r["perturbation_type"]}
    records.append(rec)
    # the same problems with the worked solution, for the loss on solution tokens of
    # text from outside the training distribution (scripts/eval_nll.py)
    with_solution.append(dict(rec, solution=r["solution"].strip()))
write("gsmplus", records)
with open(f"{args.out}/gsmplus_sol.jsonl", "w") as f:
    for r in with_solution:
        f.write(json.dumps(r) + "\n")
print(f"gsmplus_sol: {len(with_solution)} problems with their solutions")

records = []
for path in filter(None, args.svamp.split(",")):
    for r in json.load(open(path)):
        q = f"{r['Body'].strip()} {r['Question'].strip()}"
        records.append({"prompt": PROMPT.format(q), "answer": num(r["Answer"]), "type": r.get("Type", ""),
                        "seen": key(q) in pool})
write("svamp", records)

# GSM-Symbolic: the worked solution is in "answer" and ends with "#### <number>"
for path, stem in zip(args.gsmsym.split(","), ("gsmsym", "gsmsym_p1", "gsmsym_p2")):
    if not path:
        continue
    records = []
    for line in open(path):
        r = json.loads(line)
        ans = str(r["answer"]).rsplit("####", 1)[-1].strip().replace(",", "")
        if not re.match(r"^-?\d+(\.\d+)?$", ans):
            continue
        # every fifty lines share a template: the cluster a bootstrap should resample
        records.append({"prompt": PROMPT.format(r["question"].strip()), "answer": num(ans),
                        "template": r["original_id"]})
    write(stem, records)

# GSM1k: an independent set of GSM8K-style problems, arrow format
import pyarrow as pa

with pa.memory_map(args.gsm1k) as src:
    table = pa.ipc.open_stream(src).read_all()
records = []
for r in table.to_pylist():
    ans = str(r["answer"]).rsplit("####", 1)[-1].strip().replace(",", "")
    if re.match(r"^-?\d+(\.\d+)?$", ans):
        records.append({"prompt": PROMPT.format(r["question"].strip()), "answer": num(ans)})
write("gsm1k", records)

# MATH: the answer is the last \boxed{} of the worked solution, kept as written
records = []
for path in sorted(glob.glob(args.math)):
    for r in pq.read_table(path).to_pylist():
        sol = r["solution"]
        k = sol.rfind("\\boxed{")
        if k < 0:
            continue
        depth, j = 0, k + len("\\boxed")
        while j < len(sol):
            depth += (sol[j] == "{") - (sol[j] == "}")
            if depth == 0:
                break
            j += 1
        inner = sol[k + len("\\boxed{"):j].strip()
        if not inner:
            continue
        records.append({"prompt": PROMPT.format(r["problem"].strip()), "answer": inner,
                        "type": r["type"], "level": r["level"]})
write("math", records)

records = []
for r in pq.read_table(args.asdiv).to_pylist():
    m = PLAIN.match(str(r["answer"]).strip())
    if not m:
        continue
    q = f"{str(r['body']).strip()} {str(r['question']).strip()}"
    records.append({"prompt": PROMPT.format(q), "answer": num(m.group(1)), "type": r.get("solution_type", ""),
                    "seen": key(q) in pool})
write("asdiv", records)
