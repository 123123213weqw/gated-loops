"""Training pool and held-out problems for the from-scratch runs on maths.

OpenMathInstruct-2, its GSM8K half: word problems, each with worked solutions
that end in the answer, and the answer on its own. A document is

    Problem:
    {problem}

    Solution:
    {solution}<|endoftext|>

with the problem and the solution tokenised apart, so that a prompt is a prefix
of every document that shares it and generated answers are scored the way the
training data was built. The split is by problem: every solution of a held-out
problem is held out, and no arm sees a problem it is scored on. The held-out
file keeps one solution per problem with the prompt and the answer apart from
the solution, for the loss on the solution and for generated answers to be
checked. Training documents are packed into blocks, shuffled first.

    python3 scripts/math_pool.py --out /data/wangyue/runs/math_scratch
"""

import argparse
import collections
import glob
import hashlib
import json
import os
import random
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/data/wangyue/datasets/openmath2/data")
ap.add_argument("--tokenizer", default="/data/wangyue/models/SmolLM-135M")
ap.add_argument("--gsm8k_test", default="/data/wangyue/datasets/gsm8k/test.parquet")
ap.add_argument("--orca", default="/data/wangyue/datasets/math/orca.parquet",
                help="orca-math: 200k more word problems, one prose solution each, for the training pool only")
ap.add_argument("--sources", default="augmented_gsm8k,gsm8k")
ap.add_argument("--heldout_problems", type=int, default=3000)
ap.add_argument("--max_samples", type=int, default=850_000)
ap.add_argument("--block", type=int, default=1024)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="/data/wangyue/runs/math_scratch")
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.tokenizer)
eos = tok.eos_token_id
PROMPT = "Problem:\n{}\n\nSolution:\n"
sources = set(args.sources.split(","))


def prompt_of(p):
    return PROMPT.format(p.strip())


# every solution of every GSM8K-style problem, once
by_problem = collections.defaultdict(list)
seen = set()
n_rows = 0
for f in sorted(glob.glob(f"{args.data}/*.parquet")):
    for r in pq.read_table(f, columns=["problem", "generated_solution", "expected_answer", "problem_source"]).to_pylist():
        n_rows += 1
        if r["problem_source"] not in sources:
            continue
        p, s = r["problem"].strip(), r["generated_solution"].strip()
        h = hashlib.blake2b((p + "\x00" + s).encode(), digest_size=8).digest()
        if h in seen:
            continue
        seen.add(h)
        by_problem[p].append((s, str(r["expected_answer"]).strip()))
print(f"{n_rows} rows read; {len(by_problem)} distinct GSM8K-style problems, {len(seen)} distinct solutions", flush=True)

rng = random.Random(args.seed)
problems = sorted(by_problem)
rng.shuffle(problems)
held = problems[:args.heldout_problems]
train = []
for p in problems[args.heldout_problems:]:
    train += [(p, s, a) for s, a in by_problem[p]]
rng.shuffle(train)
train = train[:args.max_samples]
# OpenMathInstruct-2 has 81k distinct GSM8K-style problems, about twelve
# solutions each. orca-math has 200k more problems and one solution each, in
# prose without a boxed answer; it goes into training only.
if args.orca:
    n_before = len(train)
    seen_q = set()
    for r in pq.read_table(args.orca, columns=["question", "answer"]).to_pylist():
        q, a = r["question"].strip(), r["answer"].strip()
        if q and a and q not in seen_q:
            seen_q.add(q)
            train.append((q, a, ""))
    print(f"added {len(train) - n_before} orca-math problems", flush=True)
rng.shuffle(train)

os.makedirs(args.out, exist_ok=True)
with open(f"{args.out}/valid.jsonl", "w") as f:
    for p in held:
        s, a = by_problem[p][0]
        f.write(json.dumps({"prompt": prompt_of(p), "solution": s, "answer": a}) + "\n")
if args.gsm8k_test and os.path.exists(args.gsm8k_test):
    with open(f"{args.out}/gsm8k_test.jsonl", "w") as f:
        for r in pq.read_table(args.gsm8k_test).to_pylist():
            f.write(json.dumps({"prompt": prompt_of(r["question"]), "answer": r["answer"].rsplit("####", 1)[1].strip().replace(",", "")}) + "\n")

# documents: prompt tokens, then solution tokens, then the end of text
t0 = time.time()
chunks, total = [], 0
for i in range(0, len(train), 2000):
    batch = train[i:i + 2000]
    a = tok([prompt_of(p) for p, _, _ in batch])["input_ids"]
    b = tok([s for _, s, _ in batch])["input_ids"]
    for x, y in zip(a, b):
        chunks.append(np.asarray(x + y + [eos], dtype=np.int32))
        total += len(x) + len(y) + 1
print(f"{len(train)} training documents ({len(set(p for p, _, _ in train))} distinct problems), {total / 1e6:.1f}M tokens, {total / len(train):.0f} a document, "
      f"tokenised in {time.time() - t0:.0f}s", flush=True)
flat = np.concatenate(chunks)
n = len(flat) // args.block
pool = torch.from_numpy(np.ascontiguousarray(flat[: n * args.block].reshape(n, args.block)))
torch.save(pool, f"{args.out}/pool.pt")
per_problem = collections.Counter(len(v) for v in by_problem.values())
print(f"pool {tuple(pool.shape)} blocks of {args.block}; {len(held)} held-out problems "
      f"({sum(len(by_problem[p]) for p in held)} solutions); solutions per problem, most common: "
      f"{per_problem.most_common(4)}", flush=True)
