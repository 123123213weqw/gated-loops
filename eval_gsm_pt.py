"""GSM8K in the format the pretraining runs were trained on.

Those runs continued training on web text with a fifth of the tokens being
orca-math documents rendered as "Question: ... Answer: ...". They were never
trained on a chat template, and on the chat-rendered test set they do not stop
writing: the control arm runs to the 8192-token cap on 29 of 40 problems, the
loop arm on 36. Scoring them there measures whether they still follow the chat
format, which the continued pretraining removed.

This renders each test question in the corpus's own format, generates a short
answer, and compares the final number. Same 1319 problems as everywhere else,
so the numbers are comparable with section 14's, with the caveat that the base
model is now off-distribution and only the pretrained arms compare fairly with
each other.

    python3 eval_gsm_pt.py render --out DIR
    VLLM_PYTHON eval_gsm_pt.py gen --out DIR --model CKPT
    python3 eval_gsm_pt.py score --out DIR --model CKPT
"""

import argparse
import json
import os
import re
import time

NUM = re.compile(r"-?\d[\d,]*\.?\d*")
PREFIX = "Question: "


def extract(text):
    """the last number written: the answer, in this corpus's format"""
    nums = NUM.findall(text)
    return nums[-1].replace(",", "").rstrip(".") if nums else ""


def load(path):
    import pyarrow.parquet as pq

    return [(r["question"], r["answer"].rsplit("####", 1)[1].strip().replace(",", ""))
            for r in pq.read_table(path).to_pylist()]


def name_of(m):
    return os.path.basename(os.path.normpath(m))


def render(args):
    rows = load(args.data)[:args.n]
    with open(f"{args.out}/pt_prompts.jsonl", "w") as f:
        for i, (q, gold) in enumerate(rows):
            f.write(json.dumps({"i": i, "gold": gold, "prompt": f"{PREFIX}{q}\n\nAnswer: "}) + "\n")
    print(f"rendered {len(rows)} prompts in the corpus format", flush=True)


def gen(args):
    from vllm import LLM, SamplingParams

    rows = [json.loads(l) for l in open(f"{args.out}/pt_prompts.jsonl")]
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=2048,
              gpu_memory_utilization=args.gpu_frac, seed=0, max_num_seqs=128)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, stop=["\n\n"])
    t0 = time.time()
    outs = llm.generate([r["prompt"] for r in rows], sp)
    path = f"{args.out}/{name_of(args.model)}_pt_gen.jsonl"
    with open(path, "w") as f:
        for r, o in zip(rows, outs):
            c = o.outputs[0]
            f.write(json.dumps({"i": r["i"], "n": len(c.token_ids),
                                "finish": c.finish_reason, "text": c.text}) + "\n")
    print(f"decoded {len(outs)} in {(time.time() - t0) / 60:.1f} min -> {path}", flush=True)


def score(args):
    rows = [json.loads(l) for l in open(f"{args.out}/pt_prompts.jsonl")]
    gen_ = {r["i"]: r for r in map(json.loads, open(f"{args.out}/{name_of(args.model)}_pt_gen.jsonl"))}
    ok = [int(extract(gen_[r["i"]]["text"]) == r["gold"]) for r in rows]
    n = len(rows)
    rec = {"model": name_of(args.model), "n": n, "acc": round(sum(ok) / n, 4),
           "mean_tokens": round(sum(gen_[r["i"]]["n"] for r in rows) / n, 1),
           "capped": sum(gen_[r["i"]]["finish"] == "length" for r in rows), "ok": ok}
    print(json.dumps({k: v for k, v in rec.items() if k != "ok"}), flush=True)
    with open(f"{args.out}/{name_of(args.model)}_pt_score.json", "w") as f:
        json.dump(rec, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["render", "gen", "score"])
    ap.add_argument("--model", default="/data/wangyue/models/loopgate_qwen3-1.7b")
    ap.add_argument("--data", default="/data/wangyue/datasets/gsm8k/test.parquet")
    ap.add_argument("--out", default="/data/wangyue/runs/pretrain1/eval/pt")
    ap.add_argument("--n", type=int, default=1319)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--gpu_frac", type=float, default=0.8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    {"render": render, "gen": gen, "score": score}[args.stage](args)


if __name__ == "__main__":
    main()
