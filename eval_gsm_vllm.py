"""GSM8K accuracy for a checkpoint, decoded with vLLM. Three stages.

The in-process sampler in sft_think.py decodes at about 150 tokens a second, so
200 problems took 48-66 minutes and the full test set was out of reach. vLLM
does the same greedy decoding on an exported checkpoint (a plain Qwen3 file,
the looped block copied per pass) in a few minutes.

The decode runs to a generous cap and the same output is then scored at each
cap in --caps: with greedy decoding the first k tokens do not depend on the
cap, so one decode gives the accuracy a smaller cap would have produced. A
trace cut off at the cap counts as wrong, so the accuracy at 3072 is a lower
bound on what the model can do, and two models that differ in how much they
write are penalised differently by a cap.

  render  system python: prompts and gold answers from the test set
  gen     the vLLM environment: greedy decoding, token ids kept
  score   system python: exact match on the final number, at each cap

    python3 eval_gsm_vllm.py render --out DIR [--n 1319]
    VLLM_PYTHON eval_gsm_vllm.py gen --out DIR --model CKPT
    python3 eval_gsm_vllm.py score --out DIR --model CKPT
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


def name_of(model):
    return os.path.basename(os.path.normpath(model))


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
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_frac, seed=0, max_num_seqs=args.max_num_seqs)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    t0 = time.time()
    outs = llm.generate([r["prompt"] for r in rows], sp)
    path = f"{args.out}/{name_of(args.model)}_gen.jsonl"
    with open(path, "w") as f:
        for r, o in zip(rows, outs):
            c = o.outputs[0]
            f.write(json.dumps({"i": r["i"], "n": len(c.token_ids), "finish": c.finish_reason,
                                "ids": list(c.token_ids)}) + "\n")
    print(f"decoded {len(outs)} problems in {(time.time() - t0) / 60:.1f} min -> {path}", flush=True)


def score(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    rows = [json.loads(l) for l in open(f"{args.out}/test_prompts.jsonl")]
    gen_ = {r["i"]: r for r in map(json.loads, open(f"{args.out}/{name_of(args.model)}_gen.jsonl"))}
    caps = sorted(int(x) for x in args.caps.split(","))
    rec = {"model": name_of(args.model), "n": len(rows), "acc": {}, "capped": {},
           "mean_tokens": {}, "ok": {}}
    for k in caps:
        ok = [int(extract(tok.decode(gen_[r["i"]]["ids"][:k], skip_special_tokens=True)) == r["gold"])
              for r in rows]
        rec["acc"][str(k)] = round(sum(ok) / len(rows), 4)
        rec["capped"][str(k)] = sum(gen_[r["i"]]["n"] >= k for r in rows)
        rec["mean_tokens"][str(k)] = round(sum(min(gen_[r["i"]]["n"], k) for r in rows) / len(rows), 1)
        rec["ok"][str(k)] = ok
    print(json.dumps({k: v for k, v in rec.items() if k != "ok"}), flush=True)
    with open(f"{args.out}/{name_of(args.model)}_score.json", "w") as f:
        json.dump(rec, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["render", "gen", "score"])
    ap.add_argument("--model", default="/data/wangyue/models/loopgate_qwen3-1.7b")
    ap.add_argument("--data", default="/data/wangyue/datasets/gsm8k/test.parquet")
    ap.add_argument("--out", default="/data/wangyue/runs/gsm8k3/eval")
    ap.add_argument("--n", type=int, default=1319)
    ap.add_argument("--max_new_tokens", type=int, default=8192)
    ap.add_argument("--max_model_len", type=int, default=9216)
    ap.add_argument("--caps", default="3072,6144,8192", help="token caps to score the decode at")
    ap.add_argument("--gpu_frac", type=float, default=0.85)
    ap.add_argument("--max_num_seqs", type=int, default=256)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    {"render": render, "gen": gen, "score": score}[args.stage](args)


if __name__ == "__main__":
    main()
