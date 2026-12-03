"""Generated answers to held-out problems, for the from-scratch checkpoints.

The from-scratch runs of scratch_lm.py are scored on maths two ways: the loss
on the solution tokens of problems held out by math_pool.py, and what the
model actually answers. This does the second. Every problem is put as the
training documents start, "Problem: ... Solution:", and the model continues it
greedy until the end of text or the cap. The answer is the content of the last
\\boxed{...}, or failing that the last number written, compared with the
expected answer as a number when both are numbers.

    VLLM_PYTHON scratch_eval.py --model RUNS/math_scratch/ckpt/loop12_s0 --out RUNS/math_scratch/eval
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
from answers import extract, same  # noqa: E402  the answer extraction and comparison, shared with eval_maj.py

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--problems", default="/data/wangyue/runs/math_scratch")
ap.add_argument("--files", default="gsm8k_test.jsonl,valid.jsonl")
ap.add_argument("--out", default="/data/wangyue/runs/math_scratch/eval")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--max_tokens", type=int, default=640)
ap.add_argument("--gpu_frac", type=float, default=0.6)
args = ap.parse_args()

from vllm import LLM, SamplingParams  # noqa: E402

name = os.path.basename(os.path.normpath(args.model))
os.makedirs(args.out, exist_ok=True)
llm = LLM(model=args.model, dtype="bfloat16", max_model_len=1536, gpu_memory_utilization=args.gpu_frac,
          seed=0, max_num_seqs=256)
eos = llm.get_tokenizer().eos_token
for fname in args.files.split(","):
    rows = [json.loads(l) for l in open(os.path.join(args.problems, fname))][:args.limit or None]
    t0 = time.time()
    outs = llm.generate([r["prompt"] for r in rows], SamplingParams(temperature=0.0, max_tokens=args.max_tokens,
                                                                   stop=[eos]))
    recs = []
    for r, o in zip(rows, outs):
        c = o.outputs[0]
        pred = extract(c.text)
        recs.append({"gold": r["answer"], "pred": pred, "ok": int(same(pred, r["answer"])),
                     "n": len(c.token_ids), "finished": c.finish_reason == "stop", "text": c.text})
    n = len(recs)
    rec = {"model": name, "file": fname, "n": n, "acc": round(sum(x["ok"] for x in recs) / n, 4),
           "capped": sum(not x["finished"] for x in recs),
           "acc_finished": round(sum(x["ok"] for x in recs) / max(1, sum(x["finished"] for x in recs)), 4),
           "mean_tokens": round(sum(x["n"] for x in recs) / n, 1)}
    print(json.dumps(rec), f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    with open(f"{args.out}/{name}.{os.path.splitext(fname)[0]}.jsonl", "w") as f:
        for x in recs:
            f.write(json.dumps(x) + "\n")
    with open(f"{args.out}/{name}.{os.path.splitext(fname)[0]}.score.json", "w") as f:
        json.dump(rec, f)
