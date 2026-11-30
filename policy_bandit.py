"""REINFORCE over the loop count, with the comparisons that make it readable.

The LM is frozen and depth-robust (trained with --loops_random); only a small
policy head is learned. For each problem the head picks L; the reward is
`correct - lam * (L - 1)`.

Three things keep the result honest:
  * the head is trained on part of the problem set and scored on a held-out part;
  * every constant policy (always L=1, always L=2, ...) is measured on the same
    held-out part, because a low mean L on its own is achievable by always
    picking the cheapest depth;
  * the checkpoint is loaded into the base layout before the stack is repeated
    (see scripts/canonicalize.py).

    python3 policy_bandit.py --ckpt runs/code/rl_random_canon.pt --iters 12
"""

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import eval_code as E


class Policy(nn.Module):
    def __init__(self, d, n_actions=3):
        super().__init__()
        self.fc = nn.Linear(d, n_actions)

    def forward(self, h):
        return self.fc(h)


def build(model_dir, ckpt, dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
    if ckpt:
        # base layout only: loading into an already-repeated stack would write
        # coda weights into the shared block
        ck = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(ck["state"], strict=True)
    base = list(model.model.layers)
    types = getattr(model.config, "layer_types", None)
    base_types = list(types) if types else []
    model.cuda().eval()
    return model, tok, base, base_types, model.config.hidden_size


def set_depth(model, base, base_types, lo, hi, n):
    seq = base[:lo] + base[lo:hi] * n + base[hi:]
    model.model.layers = nn.ModuleList(seq)
    model.config.num_hidden_layers = len(seq)
    if base_types:
        model.config.layer_types = (base_types[:lo] + base_types[lo:hi] * n
                                    + base_types[hi:])


def make_prompt(tok, task_prompt):
    msg = [{"role": "user", "content":
            "Complete the following Python function. Reply with code only.\n\n"
            + task_prompt}]
    return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


@torch.no_grad()
def prompt_states(model, tok, prompts):
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    return model.model(**enc).last_hidden_state[:, -1].float()


@torch.no_grad()
def generate(model, tok, prompts, bs, max_new_tokens, depth):
    comps = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True).to("cuda")
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True,
                             temperature=0.8, top_p=0.95,
                             pad_token_id=tok.pad_token_id,
                             use_cache=(depth == 1))
        for j in range(out.size(0)):
            txt = tok.decode(out[j, enc["input_ids"].shape[1]:],
                             skip_special_tokens=True).split("<|im_end|>")[0]
            m = re.search(r"```(?:python)?\n(.*?)```", txt, re.S)
            comps.append(m.group(1) if m else txt)
    return comps


@torch.no_grad()
def score(model, tok, base, base_types, args, prompts, items, acts, depths):
    """run every problem at its chosen depth; per-problem 0/1"""
    correct = [0.0] * len(items)
    for di, depth in enumerate(depths):
        sel = [j for j in range(len(items)) if acts[j] == di]
        if not sel:
            continue
        set_depth(model, base, base_types, args.lo, args.hi, depth)
        comps = generate(model, tok, [prompts[j] for j in sel], args.bs,
                         args.max_new_tokens, depth)
        jobs = [(args.bench, items[j][0], items[j][1], items[j][2], c, tok)
                for j, c in zip(sel, comps)]
        with ThreadPoolExecutor(max_workers=8) as ex:
            oks = list(ex.map(E.run_one, jobs))
        for j, ok in zip(sel, oks):
            correct[j] = float(ok)
    return correct


def summarize(correct, acts, depths, lam):
    ls = [depths[a] for a in acts]
    acc = sum(correct) / len(correct)
    mean_l = sum(ls) / len(ls)
    return {"pass@1": round(acc, 4), "mean_L": round(mean_l, 3),
            "score": round(acc - lam * (mean_l - 1), 4),
            "chosen": {str(depths[i]): acts.count(i) for i in range(len(depths))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/wangyue/models/Qwen_Qwen3-1.7B")
    ap.add_argument("--ckpt", default="/data/wangyue/runs/code/rl_random_canon.pt")
    ap.add_argument("--bench", default="humaneval")
    ap.add_argument("--data_dir", default="/data/wangyue/datasets/code")
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--bs", type=int, default=6, help="generation batch")
    ap.add_argument("--max_new_tokens", type=int, default=320)
    ap.add_argument("--lam", type=float, default=0.05, help="price per extra pass")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lo", type=int, default=10)
    ap.add_argument("--hi", type=int, default=20)
    ap.add_argument("--depths", default="1,2,3")
    ap.add_argument("--holdout_frac", type=float, default=0.4)
    ap.add_argument("--samples_const", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/data/wangyue/runs/code/bandit.jsonl")
    args = ap.parse_args()

    depths = [int(x) for x in args.depths.split(",")]
    items = E.load(args.bench, os.path.join(args.data_dir, f"{args.bench}.parquet"))
    model, tok, base, base_types, d = build(args.model, args.ckpt)
    prompts = [make_prompt(tok, p) for p, _, _ in items]

    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(items), generator=g).tolist()
    n_hold = int(len(items) * args.holdout_frac)
    hold, train = perm[:n_hold], perm[n_hold:]
    h_items, h_prompts = [items[i] for i in hold], [prompts[i] for i in hold]
    print(f"[bandit] train {len(train)} / holdout {n_hold}, depths {depths}, "
          f"lam {args.lam}", flush=True)

    # every constant policy, on the held-out problems
    const = {}
    for di, depth in enumerate(depths):
        accs = []
        for _ in range(args.samples_const):
            c = score(model, tok, base, base_types, args, h_prompts, h_items,
                      [di] * len(h_items), depths)
            accs.append(sum(c) / len(c))
        acc = sum(accs) / len(accs)
        const[depth] = {"pass@1": round(acc, 4),
                        "score": round(acc - args.lam * (depth - 1), 4)}
        print(f"constant L={depth}: {const[depth]}", flush=True)
    best_const = max(const.values(), key=lambda v: v["score"])

    pol = Policy(d, len(depths)).cuda()
    opt = torch.optim.AdamW(pol.parameters(), lr=args.lr)
    for it in range(1, args.iters + 1):
        idx = [train[k] for k in torch.randperm(len(train), generator=g)[:args.batch].tolist()]
        sub, sp = [items[i] for i in idx], [prompts[i] for i in idx]

        set_depth(model, base, base_types, args.lo, args.hi, 1)   # fixed feature depth
        logits = pol(prompt_states(model, tok, sp))
        act = torch.multinomial(F.softmax(logits, dim=-1), 1).squeeze(1)
        logp = F.log_softmax(logits, dim=-1).gather(1, act.view(-1, 1)).squeeze(1)
        acts = act.tolist()

        correct = score(model, tok, base, base_types, args, sp, sub, acts, depths)
        rewards = torch.tensor([c - args.lam * (depths[a] - 1)
                                for c, a in zip(correct, acts)], device="cuda")
        loss = -(logp * (rewards - rewards.mean())).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        rec = {"iter": it, "split": "train", **summarize(correct, acts, depths, args.lam)}
        print(json.dumps(rec), flush=True)
        with open(args.out, "a") as f:
            f.write(json.dumps({**rec, "ckpt": args.ckpt}) + "\n")

    # held-out, greedy policy, several samples to average over sampling noise
    set_depth(model, base, base_types, args.lo, args.hi, 1)
    with torch.no_grad():
        acts = pol(prompt_states(model, tok, h_prompts)).argmax(-1).tolist()
    runs = []
    for _ in range(args.samples_const):
        runs.append(score(model, tok, base, base_types, args, h_prompts, h_items,
                          acts, depths))
    correct = [sum(col) / len(runs) for col in zip(*runs)]
    final = {"split": "holdout", "policy": "learned_greedy",
             **summarize(correct, acts, depths, args.lam),
             "best_constant_score": best_const["score"]}
    print(json.dumps(final), flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps({**final, "ckpt": args.ckpt}) + "\n")


if __name__ == "__main__":
    main()
