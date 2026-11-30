#!/usr/bin/env python3
"""pass@1 on HumanEval / MBPP with a subprocess sandbox.

The point is to find out whether a 1.7B model has any headroom on code at all
before spending loop experiments on it: a task sitting at 2% cannot show a
difference of one or two points.

    python3 eval_code.py --bench humaneval --model .../Qwen_Qwen3-1.7B --limit 0
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def read_rows(path):
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def load(bench, path):
    rows = read_rows(path)
    if bench == "humaneval":
        return [(r["prompt"], r["test"], r["entry_point"]) for r in rows]
    # MBPP sanitized: natural-language prompt; test_list is a *stringified* list
    import ast

    out = []
    for r in rows:
        try:
            tl = ast.literal_eval(r["test_list"])
        except Exception:
            tl = []
        imports = ""
        try:
            imports = "\n".join(ast.literal_eval(r.get("test_imports") or "[]"))
        except Exception:
            pass
        out.append((r["prompt"], imports + "\n" + "\n".join(tl), None))
    return out


def make_program(bench, prompt, completion, tests, entry, tok):
    """assemble a runnable program, cutting the completion at the end of the
    target function so trailing prose does not break the file"""
    import ast

    if bench == "humaneval":
        code = prompt + completion
        try:
            tree = ast.parse(code)
            endline = None
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name == entry:
                    endline = node.end_lineno
            if endline:
                code = "\n".join(code.splitlines()[:endline])
        except SyntaxError:
            pass
        return code + "\n\n" + tests + f"\n\ncheck({entry})\n"
    return prompt + completion + "\n\n" + tests + "\n"


def run_one(args):
    bench, prompt, tests, entry, completion, tok = args
    prog = make_program(bench, prompt, completion, tests, entry, tok)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(prog)
        path = f.name
    try:
        r = subprocess.run([sys.executable, "-I", path], capture_output=True,
                           timeout=8)
        ok = r.returncode == 0
    except subprocess.TimeoutExpired:
        ok = False
    finally:
        os.unlink(path)
    return ok


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/wangyue/models/Qwen_Qwen3-1.7B")
    ap.add_argument("--bench", default="humaneval", choices=["humaneval", "mbpp"])
    ap.add_argument("--data_dir", default="/data/wangyue/datasets/code")
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=320)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--only", default="", help="comma list of task indices")
    ap.add_argument("--loop_start", type=int, default=0)
    ap.add_argument("--loop_end", type=int, default=0)
    ap.add_argument("--loops", type=int, default=1)
    ap.add_argument("--ckpt", default="", help="checkpoint saved by retrofit2 --save_final")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", default="/data/wangyue/runs/code/results.jsonl")
    args = ap.parse_args()

    path = os.path.join(args.data_dir, f"{args.bench}.parquet")
    items = load(args.bench, path)
    if args.only:
        keep = [int(x) for x in args.only.split(",")]
        items = [items[i] for i in keep]
    if args.limit:
        items = items[:args.limit]
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model,
                                                 dtype=torch.bfloat16)
    if args.ckpt:
        # base layout first: loading into an already-repeated stack writes coda
        # weights into the shared block. Checkpoints must be in base form.
        ck = torch.load(args.ckpt, map_location="cpu")
        model.load_state_dict(ck["state"], strict=True)
        print(f"ckpt {args.ckpt}: loaded strict", flush=True)
    model.cuda().eval()
    if args.loop_end > args.loop_start:
        base_layers = list(model.model.layers)
        types = getattr(model.config, "layer_types", None)
        model.model.layers = torch.nn.ModuleList(
            base_layers[:args.loop_start]
            + base_layers[args.loop_start:args.loop_end] * args.loops
            + base_layers[args.loop_end:])
        model.config.num_hidden_layers = len(model.model.layers)
        if types:
            model.config.layer_types = (list(types[:args.loop_start])
                                        + list(types[args.loop_start:args.loop_end]) * args.loops
                                        + list(types[args.loop_end:]))
        print(f"looped: {len(model.model.layers)} passes", flush=True)

    prompts = []
    for prompt, tests, entry in items:
        msg = [{"role": "user", "content":
                "Complete the following Python function. Reply with code only.\n\n"
                + prompt}]
        prompts.append(tok.apply_chat_template(msg, tokenize=False,
                                               add_generation_prompt=True,
                                               enable_thinking=False))

    # k independent samples per problem, so we can split the set into
    # stable-correct / unstable / stable-wrong. Only the middle group can be
    # rescued by more compute.
    per_task = {i: 0 for i in range(len(items))}
    n_trunc = 0
    for rnd in range(args.samples):
        comps = []
        for i in range(0, len(prompts), args.bs):
            enc = tok(prompts[i:i + args.bs], return_tensors="pt",
                      padding=True).to("cuda")
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens,
                                 use_cache=(args.loops == 1),
                                 do_sample=args.samples > 1,
                                 temperature=args.temperature if args.samples > 1 else 1.0,
                                 top_p=0.95, pad_token_id=tok.pad_token_id)
            new = out[:, enc["input_ids"].shape[1]:]
            done = (new == tok.pad_token_id).any(1) | (new == tok.eos_token_id).any(1)
            n_trunc += int((~done).sum())      # hit the token cap without finishing
            for j in range(out.size(0)):
                txt = tok.decode(out[j, enc["input_ids"].shape[1]:],
                                 skip_special_tokens=True)
                txt = txt.split("<|im_end|>")[0]
                m = re.search(r"```(?:python)?\n(.*?)```", txt, re.S)
                comps.append(m.group(1) if m else txt)
        jobs = [(args.bench, p, t, e, c, tok) for (p, t, e), c in zip(items, comps)]
        with ThreadPoolExecutor(max_workers=8) as ex:
            oks = list(ex.map(run_one, jobs))
        for i, ok in enumerate(oks):
            per_task[i] += int(ok)
        print(f"  sample {rnd+1}/{args.samples}: "
              f"pass@1 {(sum(oks)/len(oks)):.3f}", flush=True)

    k = args.samples
    stable_ok = [i for i, c in per_task.items() if c == k]
    unstable = [i for i, c in per_task.items() if 0 < c < k]
    stable_bad = [i for i, c in per_task.items() if c == 0]
    rec = {"tag": args.tag, "bench": args.bench, "samples": k, "truncated": n_trunc,
           "n": len(items), "pass@1": round(sum(per_task.values()) / (k * len(items)), 4),
           "stable_correct": len(stable_ok), "unstable": len(unstable),
           "stable_wrong": len(stable_bad),
           "unstable_detail": {str(i): per_task[i] for i in unstable}}
    print(json.dumps(rec), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
