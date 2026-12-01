"""Sample the model's own thinking traces for GSM8K training problems, with vLLM.

Same filter as gen_traces.py (keep only traces whose final answer is right), but
with vLLM's batched decoding: HF `generate` runs at about 60 ms per step here.
The vLLM environment on this machine has a broken `transformers`, so the work is
split into three stages and only `gen` runs inside that environment.

    python3 gen_traces_vllm.py render --n 4000 --out DIR
    /data/wangyue/envs/vllm/bin/python gen_traces_vllm.py gen --out DIR
    python3 gen_traces_vllm.py filter --out DIR
"""

import argparse
import json
import os
import time


def extract(text):
    import re
    num = re.compile(r"-?\d[\d,]*\.?\d*")
    nums = num.findall(text.split("\\boxed")[-1]) or num.findall(text)
    return nums[-1].replace(",", "").rstrip(".") if nums else ""


def load_gsm8k(path):
    import pyarrow.parquet as pq

    out = []
    for r in pq.read_table(path).to_pylist():
        ans = r["answer"]
        cot, final = ans.rsplit("####", 1)
        out.append((r["question"], cot.strip(), final.strip().replace(",", "")))
    return out


def render(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    data = load_gsm8k(args.data)[:args.n]
    with open(f"{args.out}/prompts.jsonl", "w") as f:
        for q, _, gold in data:
            msgs = [{"role": "user", "content": q}]
            prompt = tok.apply_chat_template(msgs, tokenize=False,
                                             add_generation_prompt=True,
                                             enable_thinking=True)
            f.write(json.dumps({"q": q, "gold": gold, "prompt": prompt}) + "\n")
    print(f"rendered {len(data)} prompts", flush=True)


def gen(args):
    from vllm import LLM, SamplingParams

    rows = [json.loads(l) for l in open(f"{args.out}/prompts.jsonl")]
    llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed,
              gpu_memory_utilization=args.gpu_frac, max_model_len=4096)
    sp = SamplingParams(temperature=args.temperature, top_p=0.95, top_k=20,
                        max_tokens=args.max_new_tokens, seed=args.seed)
    t0 = time.time()
    outs = llm.generate([r["prompt"] for r in rows], sp)
    with open(f"{args.out}/raw.jsonl", "w") as f:
        for r, o in zip(rows, outs):
            c = o.outputs[0]
            f.write(json.dumps({"token_ids": list(c.token_ids), "text": c.text}) + "\n")
    print(f"generated {len(outs)} in {(time.time() - t0) / 60:.1f} min", flush=True)


def filter_(args):
    rows = [json.loads(l) for l in open(f"{args.out}/prompts.jsonl")]
    raw = [json.loads(l) for l in open(f"{args.out}/raw.jsonl")]
    kept = ntok = capped = 0
    with open(f"{args.out}/traces.jsonl", "w") as f:
        for r, o in zip(rows, raw):
            ids = o["token_ids"]
            ntok += len(ids)
            capped += int(len(ids) >= args.max_new_tokens)
            if extract(o["text"]) == r["gold"] and 0 < len(ids) < args.max_new_tokens:
                kept += 1
                f.write(json.dumps({"q": r["q"], "gen_ids": ids, "n": len(ids)}) + "\n")
    print(json.dumps({"tried": len(rows), "kept": kept, "rate": round(kept / len(rows), 4),
                      "mean_tokens": round(ntok / len(rows), 1), "capped": capped}),
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["render", "gen", "filter"])
    ap.add_argument("--model", default="/data/wangyue/models/loopgate_qwen3-1.7b")
    ap.add_argument("--data", default="/data/wangyue/datasets/gsm8k/train.parquet")
    ap.add_argument("--out", default="/data/wangyue/runs/gsm8k2")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--max_new_tokens", type=int, default=3072)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu_frac", type=float, default=0.85)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    {"render": render, "gen": gen, "filter": filter_}[args.stage](args)


if __name__ == "__main__":
    main()
