"""Majority voting over sampled answers, the same problems as scratch_eval.py.

Greedy decoding asks what one answer is; sampling several and taking the most
frequent asks what the model knows. The loop's case in section 17 is about
compute at inference, so the natural question is whether its answers get
better when there are eight of them. Each problem is sampled k times at
temperature 0.7, every sample's answer is extracted the way scratch_eval.py
extracts it, and the modal answer is scored.

    python3 scripts/eval_maj.py --model RUNS/math_scratch/ckpt/mid12_s0 --problems .../math_scratch \
        --files gsmplus.jsonl --k 8 --out .../math_scratch/eval --gpu_frac 0.3
"""

import argparse
import collections
import json
import os
import time

from answers import extract, same  # the same answer extraction and comparison

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--problems", default="/data/wangyue/runs/math_scratch")
ap.add_argument("--files", default="gsm8k_test.jsonl,gsmplus.jsonl")
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--temp", type=float, default=0.7)
ap.add_argument("--top_p", type=float, default=0.95)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--max_tokens", type=int, default=640)
ap.add_argument("--out", default="/data/wangyue/runs/math_scratch/eval")
ap.add_argument("--gpu_frac", type=float, default=0.3)
args = ap.parse_args()

from vllm import LLM, SamplingParams  # noqa: E402

name = os.path.basename(os.path.normpath(args.model))
os.makedirs(args.out, exist_ok=True)
llm = LLM(model=args.model, dtype="bfloat16", max_model_len=1536, gpu_memory_utilization=args.gpu_frac,
          seed=0, max_num_seqs=256)
eos = llm.get_tokenizer().eos_token
for fname in args.files.split(","):
    rows = [json.loads(l) for l in open(os.path.join(args.problems, fname))][: args.limit or None]
    t0 = time.time()
    outs = llm.generate([r["prompt"] for r in rows],
                        SamplingParams(n=args.k, temperature=args.temp, top_p=args.top_p,
                                       max_tokens=args.max_tokens, stop=[eos]))
    recs = []
    for r, o in zip(rows, outs):
        answers = [extract(c.text) for c in o.outputs]
        votes = collections.Counter(a for a in answers if a)
        maj = votes.most_common(1)[0][0] if votes else ""
        recs.append({"gold": r["answer"], "maj": maj, "ok": int(same(maj, r["answer"])),
                     "greedy_ok": int(same(answers[0], r["answer"])), "votes": votes.most_common(3)})
    n = len(recs)
    rec = {"model": name, "file": fname, "k": args.k, "temp": args.temp, "n": n,
           "acc_maj": round(sum(x["ok"] for x in recs) / n, 4),
           "acc_greedy_of_samples": round(sum(x["greedy_ok"] for x in recs) / n, 4)}
    print(json.dumps(rec), f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    stem = os.path.splitext(fname)[0]
    with open(f"{args.out}/{name}.{stem}.maj{args.k}.jsonl", "w") as f:
        for x in recs:
            f.write(json.dumps(x) + "\n")
    with open(f"{args.out}/{name}.{stem}.maj{args.k}.json", "w") as f:
        json.dump(rec, f)
