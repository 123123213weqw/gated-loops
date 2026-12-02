"""GSM8K accuracy for a checkpoint, decoded with vLLM. Three stages.

The in-process sampler in sft_think.py decodes at about 150 tokens a second, so
200 problems took 48-66 minutes and the full test set was out of reach. vLLM
does the same greedy decoding on an exported checkpoint (a plain Qwen3 file,
the looped block copied per pass) in a few minutes.

  render  system python: prompts and gold answers from the test set
  gen     the vLLM environment: greedy decoding, per-problem token counts
  score   system python: exact match on the final number, per problem

    python3 eval_gsm_vllm.py render --out DIR [--n 1319]
    /data1/wangyue/hy4-flash-l40/venv/bin/python eval_gsm_vllm.py gen --out DIR --model CKPT
    python3 eval_gsm_vllm.py score --out DIR
"""

import argparse
import json
import os
import re
import time

NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def extract(text):
    nums = NUM.findall(text.split("\\boxed")[-1]) or NUM.findall(text)
    return nums[-1].replace(",", "").rstrip(".") if nums else ""


def load_gsm8k(path):
    import pyarrow.parquet as pq

    return [(r["question"], r["answer"].rsplit("####", 1)[1].strip().replace(",", ""))
            for r in pq.read_table(path).to_pylist()]


def render(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    data = load_gsm8k(args.data)[:args.n]
    with open(f"{args.out}/test_prompts.jsonl", "w") as f:
        for i, (q, gold) in enumerate(data):
            prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=True)
            f.write(json.dumps({"i": i, "gold": gold, "prompt": prompt}) + "\n")
    print(f"rendered {len(data)} test prompts", flush=True)


def gen(args):
    from vllm import LLM, SamplingParams

    rows = [json.loads(l) for l in open(f"{args.out}/test_prompts.jsonl")]
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=8192,
              gpu_memory_utilization=args.gpu_frac, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    t0 = time.time()
    outs = llm.generate([r["prompt"] for r in rows], sp)
    path = f"{args.out}/{os.path.basename(os.path.normpath(args.model))}_gen.jsonl"
    with open(path, "w") as f:
        for r, o in zip(rows, outs):
            c = o.outputs[0]
            f.write(json.dumps({"i": r["i"], "n": len(c.token_ids),
                                "finish": c.finish_reason, "text": c.text}) + "\n")
    print(f"decoded {len(outs)} problems in {(time.time() - t0) / 60:.1f} min -> {path}", flush=True)


def score(args):
    rows = [json.loads(l) for l in open(f"{args.out}/test_prompts.jsonl")]
    path = f"{args.out}/{os.path.basename(os.path.normpath(args.model))}_gen.jsonl"
    gen_ = {r["i"]: r for r in map(json.loads, open(path))}
    ok, ntok, capped = [], 0, 0
    for r in rows:
        o = gen_[r["i"]]
        ntok += o["n"]
        capped += int(o["n"] >= args.max_new_tokens)
        ok.append(int(extract(o["text"]) == r["gold"]))
    n = len(rows)
    rec = {"model": os.path.basename(os.path.normpath(args.model)), "n": n,
           "acc": round(sum(ok) / n, 4), "mean_tokens": round(ntok / n, 1), "capped": capped, "ok": ok}
    print(json.dumps({k: v for k, v in rec.items() if k != "ok"}), flush=True)
    with open(f"{args.out}/{os.path.basename(os.path.normpath(args.model))}_score.json", "w") as f:
        json.dump(rec, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["render", "gen", "score"])
    ap.add_argument("--model", default="/data/wangyue/models/loopgate_qwen3-1.7b")
    ap.add_argument("--data", default="/data/wangyue/datasets/gsm8k/test.parquet")
    ap.add_argument("--out", default="/data/wangyue/runs/gsm8k3/eval")
    ap.add_argument("--n", type=int, default=1319)
    ap.add_argument("--max_new_tokens", type=int, default=3072)
    ap.add_argument("--gpu_frac", type=float, default=0.85)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    {"render": render, "gen": gen, "score": score}[args.stage](args)


if __name__ == "__main__":
    main()
