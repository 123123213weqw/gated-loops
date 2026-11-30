"""Check the HumanEval harness against the reference solutions.

Feeding each problem's canonical solution through the same program assembly and
sandbox used for generated code must pass 164/164. If it does not, the pass@1
numbers measured with this harness are not trustworthy.

    python3 oracle_check.py
"""

import os
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq

import eval_code as E

BENCH, DATA_DIR = "humaneval", "/data/wangyue/datasets/code"
items = E.load(BENCH, os.path.join(DATA_DIR, f"{BENCH}.parquet"))
raw = pq.read_table(os.path.join(DATA_DIR, f"{BENCH}.parquet")).to_pylist()
jobs = [(BENCH, p, t, e, r["canonical_solution"], None)
        for (p, t, e), r in zip(items, raw)]
with ThreadPoolExecutor(max_workers=8) as ex:
    oks = list(ex.map(E.run_one, jobs))
print(f"canonical solutions: {sum(oks)}/{len(oks)} pass")
for (job, ok) in zip(jobs, oks):
    if not ok:
        print("  FAIL task", job[3])
