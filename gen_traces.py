"""Sample the model's own thinking traces for GSM8K training problems.

Only traces whose final answer is right are kept. They become the fine-tuning
data for the thinking-regime comparison: the dense and the looped model both
learn from traces the dense model produced itself, at a low learning rate, so
neither arm is pulled toward an outside chain-of-thought style. (Fine-tuning on
GSM8K's short hand-written solutions took this model from 0.76 to 0.16.)

    python3 gen_traces.py --n 4000 --out /data/wangyue/runs/gsm8k2/traces.jsonl
"""

import argparse
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import gsm8k as G


def extract(text):
    nums = G.NUM.findall(text.split("\\boxed")[-1]) or G.NUM.findall(text)
    return nums[-1].replace(",", "").rstrip(".") if nums else ""


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/wangyue/models/Qwen_Qwen3-1.7B")
    ap.add_argument("--data", default="/data/wangyue/datasets/gsm8k/train.parquet")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=3072)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/data/wangyue/runs/gsm8k2/traces.jsonl")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model.cuda().eval()

    data = G.load_gsm8k(args.data)[:args.n]
    kept = tried = ntok = 0
    t0 = time.time()
    with open(args.out, "w") as f:
        for i in range(0, len(data), args.bs):
            chunk = data[i:i + args.bs]
            prompts = [G.chat(tok, q, None, None, True) for q, _, _ in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
            torch.manual_seed(args.seed + i)
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens,
                                 do_sample=True, temperature=args.temperature,
                                 top_p=0.95, top_k=20, pad_token_id=tok.pad_token_id)
            new = out[:, enc["input_ids"].shape[1]:]
            texts = tok.batch_decode(new, skip_special_tokens=True)
            for (q, _, gold), ids, text in zip(chunk, new, texts):
                tried += 1
                gen = ids[ids != tok.pad_token_id].tolist()   # pad is the end token
                ntok += len(gen)
                if extract(text) == gold and 0 < len(gen) < args.max_new_tokens:
                    kept += 1
                    f.write(json.dumps({"q": q, "gen_ids": gen, "n": len(gen)}) + "\n")
            f.flush()
            done = min(i + args.bs, len(data))
            print(f"  {done}/{len(data)}  kept {kept} ({kept / tried:.3f})  "
                  f"mean tokens {ntok / tried:.0f}  {(time.time() - t0) / 60:.1f}min",
                  flush=True)
    print(json.dumps({"tried": tried, "kept": kept, "rate": kept / tried,
                      "mean_tokens": ntok / tried}), flush=True)


if __name__ == "__main__":
    main()
