"""Does each problem prefer a different loop count?

Before training any policy, check whether there is anything to allocate: run the
depth-robust looped model at several loop counts on the same problems and see
whether the best L varies by problem. If every problem prefers the same depth,
adaptive depth has no headroom.

    python3 bandit_probe.py --ckpt runs/code/rl_random.pt --samples 2 --limit 60
"""

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import eval_code as E


def build(model_dir, ckpt, lo, hi, loops, dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
    base = list(model.model.layers)
    types = getattr(model.config, "layer_types", None)
    model.model.layers = torch.nn.ModuleList(
        base[:lo] + base[lo:hi] * loops + base[hi:])
    model.config.num_hidden_layers = len(model.model.layers)
    if types:
        model.config.layer_types = (list(types[:lo]) + list(types[lo:hi]) * loops
                                    + list(types[hi:]))
    if ckpt:
        ck = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(ck["state"], strict=False)
    return model.cuda().eval(), tok


@torch.no_grad()
def run_depth(model, tok, items, args, depth):
    prompts = []
    for prompt, _, _ in items:
        msg = [{"role": "user", "content":
                "Complete the following Python function. Reply with code only.\n\n"
                + prompt}]
        prompts.append(tok.apply_chat_template(msg, tokenize=False,
                                               add_generation_prompt=True,
                                               enable_thinking=False))
    ok_count = [0] * len(items)
    for _ in range(args.samples):
        comps = []
        for i in range(0, len(prompts), args.bs):
            enc = tok(prompts[i:i + args.bs], return_tensors="pt",
                      padding=True).to("cuda")
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens,
                                 do_sample=True, temperature=0.8, top_p=0.95,
                                 pad_token_id=tok.pad_token_id,
                                 use_cache=(depth == 1))
            for j in range(out.size(0)):
                txt = tok.decode(out[j, enc["input_ids"].shape[1]:],
                                 skip_special_tokens=True).split("<|im_end|>")[0]
                m = re.search(r"```(?:python)?\n(.*?)```", txt, re.S)
                comps.append(m.group(1) if m else txt)
        jobs = [(args.bench, p, t, e, c, tok) for (p, t, e), c in zip(items, comps)]
        with ThreadPoolExecutor(max_workers=8) as ex:
            oks = list(ex.map(E.run_one, jobs))
        for i, ok in enumerate(oks):
            ok_count[i] += int(ok)
    return [c / args.samples for c in ok_count]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/wangyue/models/Qwen_Qwen3-1.7B")
    ap.add_argument("--ckpt", default="/data/wangyue/runs/code/rl_random.pt")
    ap.add_argument("--bench", default="humaneval")
    ap.add_argument("--data_dir", default="/data/wangyue/datasets/code")
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--bs", type=int, default=6)
    ap.add_argument("--max_new_tokens", type=int, default=320)
    ap.add_argument("--depths", default="1,2,3")
    ap.add_argument("--lo", type=int, default=10)
    ap.add_argument("--hi", type=int, default=20)
    ap.add_argument("--out", default="/data/wangyue/runs/code/bandit_probe.jsonl")
    args = ap.parse_args()

    items = E.load(args.bench, os.path.join(args.data_dir, f"{args.bench}.parquet"))
    items = items[:args.limit]
    results = {}
    for depth in [int(x) for x in args.depths.split(",")]:
        model, tok = build(args.model, args.ckpt, args.lo, args.hi, depth)
        rates = run_depth(model, tok, items, args, depth)
        results[depth] = rates
        print(f"L={depth}: mean pass {sum(rates)/len(rates):.3f}", flush=True)
        del model
        torch.cuda.empty_cache()

    best_count = {1: 0, 2: 0, 3: 0}
    rows = []
    for i in range(len(items)):
        rates = {d: results[d][i] for d in results}
        best = max(rates, key=lambda d: (rates[d], -d))     # ties -> smaller L
        best_count[best] = best_count.get(best, 0) + 1
        rows.append({"task": i, "rates": {str(k): v for k, v in rates.items()},
                     "best": best})
    print(f"best L per problem: {best_count}", flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps({"ckpt": args.ckpt, "n": len(items),
                            "samples": args.samples, "mean": {str(k): sum(v)/len(v)
                                                              for k, v in results.items()},
                            "best_count": best_count, "rows": rows}) + "\n")


if __name__ == "__main__":
    main()
