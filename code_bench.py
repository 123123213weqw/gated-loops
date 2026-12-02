"""Code tasks for the model's own solutions: render, generate, run the tests.

Four stages, so that only `gen` needs the vLLM environment:

  render   problems -> prompts, chat template applied         (system python)
  gen      decode every prompt, k samples each                (vLLM's python)
  filter   run each sample's tests; keep the correct ones as traces
  score    pass@1 of a decoded test set, per problem

Problems:
  train      MBPP full train + validation, 464 problems, ids disjoint from the test
  humaneval  164, completion format (the function header is given)
  mbpp       MBPP sanitized test, 257, instruction format with the tests in the prompt

`eval_code.py` reads test_list with literal_eval, but the column already holds
lists, so it appended no tests at all for MBPP and counted any program that ran
without an error as a pass. This file is checked against the reference
solutions instead (`check` stage): they must pass almost everything.

    python3 code_bench.py render --split train --out DIR
    python3 code_bench.py render --bench humaneval --out DIR
    VLLM_PYTHON code_bench.py gen --dir DIR --model CKPT [--n 32 --temperature 0.8]
    python3 code_bench.py filter --dir DIR --out traces.jsonl
    python3 code_bench.py score --dir DIR
    python3 code_bench.py check --dir DIR
"""

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

DATA = "/data/wangyue/datasets/code"
BASE = "/data/wangyue/models/loopgate_qwen3-1.7b"
CODE_ONLY = "Reply with code only."
THINK = "Think step by step first, then give the final code in a ```python block."


def rows(path):
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def train_problems():
    """MBPP full train + validation. Where the sanitized release has the problem,
    its verified tests replace the full release's."""
    full = [r for f in ("mbpp_full_train", "mbpp_full_validation") for r in rows(f"{DATA}/{f}.parquet")]
    san = {int(r["task_id"]): r for f in ("mbpp_train", "mbpp_validation") for r in rows(f"{DATA}/{f}.parquet")}
    test_ids = {int(r["task_id"]) for r in rows(f"{DATA}/mbpp.parquet")}
    out = []
    for r in full:
        i = int(r["task_id"])
        assert i not in test_ids
        tests = san[i]["test_list"] if i in san else r["test_list"]
        out.append({"id": i, "bench": "mbpp_train", "text": r["text"],
                    "setup": r.get("test_setup_code") or "", "tests": list(tests), "ref": r["code"]})
    return out


def eval_problems(bench):
    if bench == "humaneval":
        return [{"id": r["task_id"], "bench": bench, "hprompt": r["prompt"], "tests": [r["test"]],
                 "entry": r["entry_point"], "setup": "", "ref": r["canonical_solution"]}
                for r in rows(f"{DATA}/humaneval.parquet")]
    if bench == "mbpp":
        return [{"id": int(r["task_id"]), "bench": bench, "text": r["prompt"],
                 "setup": "", "tests": list(r["test_list"]), "ref": r["code"]}
                for r in rows(f"{DATA}/mbpp.parquet")]
    raise SystemExit(f"unknown bench {bench}")


def user_message(p, thinking):
    how = THINK if thinking else CODE_ONLY
    if p["bench"] == "humaneval":
        return f"Complete the following Python function. {how}\n\n{p['hprompt']}"
    tests = "\n".join(p["tests"])
    return f"{p['text']}\n\nYour code should pass these tests:\n{tests}\n{how}"


def extract(text, thinking):
    """the code the model wants graded"""
    if thinking:
        text = text.split("</think>")[-1]
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if blocks:
        return blocks[-1]
    return text


def cut_to_code(code):
    """the longest prefix that parses: prose after the function would not run.
    Returns None if no prefix parses."""
    lines = code.splitlines()
    for end in range(len(lines), 0, -1):
        try:
            ast.parse("\n".join(lines[:end]))
        except SyntaxError:
            continue
        return "\n".join(lines[:end])
    return None


def make_program(p, completion):
    if p["bench"] == "humaneval":
        # The model may answer with the body only or with the whole function; with
        # the whole one the prompt's own header becomes a stub and the model's
        # definition is the last one, which is the one the tests must call.
        code = p["hprompt"] + completion
        end = None
        try:
            for node in ast.parse(code).body:
                if isinstance(node, ast.FunctionDef) and node.name == p["entry"]:
                    end = node.end_lineno
        except SyntaxError:
            pass
        if end:
            code = "\n".join(code.splitlines()[:end])
        return code + "\n\n" + p["tests"][0] + f"\n\ncheck({p['entry']})\n"
    body = cut_to_code(completion) or completion
    head = (p["setup"].rstrip() + "\n\n") if p["setup"].strip() else ""
    return head + body.rstrip() + "\n\n\n" + "\n".join(p["tests"]) + "\n"


def run_one(args):
    prog, timeout = args
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(prog)
        path = f.name
    try:
        r = subprocess.run([sys.executable, "-I", path], capture_output=True, timeout=timeout)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        os.unlink(path)


def run_many(programs, workers=16, timeout=8):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(run_one, [(p, timeout) for p in programs]))


def render(args):
    from transformers import AutoTokenizer

    problems = train_problems() if args.split == "train" else eval_problems(args.bench)
    if args.verified:
        # only problems whose own reference solution passes its tests
        good = set(json.load(open(args.verified)))
        problems = [p for p in problems if p["id"] in good]
    if args.limit:
        problems = problems[:args.limit]
    tok = AutoTokenizer.from_pretrained(args.model)
    with open(f"{args.dir}/prompts.jsonl", "w") as f:
        for i, p in enumerate(problems):
            user = user_message(p, args.thinking)
            prompt = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=args.thinking)
            f.write(json.dumps({**p, "i": i, "user": user, "prompt": prompt}) + "\n")
    print(f"rendered {len(problems)} {args.split or args.bench} prompts, thinking={args.thinking}", flush=True)


def gen(args):
    from vllm import LLM, SamplingParams

    rows_ = [json.loads(l) for l in open(f"{args.dir}/prompts.jsonl")]
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_frac, seed=args.seed, max_num_seqs=args.max_num_seqs)
    sp = SamplingParams(temperature=args.temperature, top_p=0.95, max_tokens=args.max_tokens, n=args.n,
                        seed=args.seed)
    t0 = time.time()
    outs = llm.generate([r["prompt"] for r in rows_], sp)
    eos = llm.get_tokenizer().eos_token_id
    with open(f"{args.dir}/{args.raw}", "w") as f:
        for r, o in zip(rows_, outs):
            for k, c in enumerate(o.outputs):
                ids = list(c.token_ids)
                while ids and ids[-1] == eos:
                    ids.pop()
                f.write(json.dumps({"i": r["i"], "k": k, "token_ids": ids,
                                    "finish": c.finish_reason, "text": c.text}) + "\n")
    n = sum(len(o.outputs) for o in outs)
    print(f"decoded {n} samples for {len(rows_)} prompts in {(time.time() - t0) / 60:.1f} min", flush=True)


def load_pairs(args):
    ps = [json.loads(l) for l in open(f"{args.dir}/prompts.jsonl")]
    raw = [json.loads(l) for l in open(f"{args.dir}/{args.raw}")]
    return ps, raw


def filter_(args):
    ps, raw = load_pairs(args)
    programs = []
    for o in raw:
        code = extract(o["text"], args.thinking)
        if o["finish"] == "length":
            code = cut_to_code(code) or ""        # a truncated sample can still hold the function
        programs.append(make_program(ps[o["i"]], code))
    ok = run_many(programs)
    per = {}
    for o, g in zip(raw, ok):
        per.setdefault(o["i"], []).append((o, g))
    traces, solved = [], 0
    with open(args.out, "w") as f:
        for i, p in enumerate(ps):
            good = [(o, g) for o, g in per.get(i, []) if g]
            if good:
                solved += 1
            seen = set()
            for o, g in good:
                c = extract(o["text"], args.thinking)
                if c in seen:
                    continue
                seen.add(c)
                if len(seen) > args.per_problem:
                    break
                f.write(json.dumps({"q": p["user"], "gen_ids": o["token_ids"], "id": p["id"], "k": o["k"]}) + "\n")
                traces.append(o)
    ntok = sum(len(o["token_ids"]) for o in traces)
    print(json.dumps({"problems": len(ps), "samples": len(raw), "correct_samples": int(sum(ok)),
                      "problems_solved_at_least_once": solved, "kept_traces": len(traces),
                      "mean_tokens": round(ntok / max(1, len(traces)), 1),
                      "capped": sum(o["finish"] == "length" for o in traces)}), flush=True)


def score(args):
    """pass@1 at each cap in --caps. With greedy decoding the first k tokens do
    not depend on the cap, so one long decode scores every smaller cap too."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    ps, raw = load_pairs(args)
    raw = sorted(raw, key=lambda o: (o["i"], o["k"]))
    caps = sorted(int(x) for x in args.caps.split(",")) if args.caps else [args.max_tokens]
    rec = {"n": len(ps), "samples": len(raw), "acc": {}, "capped": {}, "mean_tokens": {}, "ok": {}}
    for k in caps:
        programs = [make_program(ps[o["i"]], extract(
            tok.decode(o["token_ids"][:k], skip_special_tokens=True), args.thinking)) for o in raw]
        ok = run_many(programs)
        rec["acc"][str(k)] = round(sum(ok) / len(ok), 4)
        rec["capped"][str(k)] = sum(len(o["token_ids"]) >= k for o in raw)
        rec["mean_tokens"][str(k)] = round(sum(min(len(o["token_ids"]), k) for o in raw) / len(raw), 1)
        rec["ok"][str(k)] = [int(g) for g in ok]
    print(json.dumps({k: v for k, v in rec.items() if k != "ok"}), flush=True)
    with open(f"{args.dir}/{args.raw.replace('_gen.jsonl', '_score.json')}", "w") as f:
        json.dump(rec, f)


def check(args):
    """the reference solution of every problem must pass its own tests"""
    problems = train_problems() if args.split == "train" else eval_problems(args.bench)
    if args.limit:
        problems = problems[:args.limit]
    ok = run_many([make_program(p, p["ref"]) for p in problems])
    bad = [p["id"] for p, g in zip(problems, ok) if not g]
    name = args.split or args.bench
    with open(f"{args.dir}/verified_{name}.json", "w") as f:
        json.dump([p["id"] for p, g in zip(problems, ok) if g], f)
    print(json.dumps({"n": len(problems), "reference_passes": int(sum(ok)), "fails_on": bad[:30]}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["render", "gen", "filter", "score", "check"])
    ap.add_argument("--split", default="", help="'train', or leave empty and give --bench")
    ap.add_argument("--bench", default="humaneval", choices=["humaneval", "mbpp"])
    ap.add_argument("--dir", default="/data/wangyue/runs/code2/train")
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=320)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--max_num_seqs", type=int, default=64)
    ap.add_argument("--gpu_frac", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raw", default="raw_gen.jsonl")
    ap.add_argument("--out", default="traces.jsonl")
    ap.add_argument("--per_problem", type=int, default=4)
    ap.add_argument("--verified", default="", help="ids written by `check`; render only those")
    ap.add_argument("--caps", default="", help="token caps to score at; default: the decode cap")
    args = ap.parse_args()
    os.makedirs(args.dir, exist_ok=True)
    {"render": render, "gen": gen, "filter": filter_, "score": score, "check": check}[args.stage](args)


if __name__ == "__main__":
    main()
