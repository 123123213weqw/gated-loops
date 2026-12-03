"""The loss on the solution tokens of a file of problems, for an exported checkpoint.

The same measurement scratch_lm.py makes of its held-out problems, on any file
of {prompt, solution} records: mean over solution tokens of the negative log
likelihood, one number per problem and their mean. Used to ask whether a
model's advantage on the held-out problems of its own distribution (section
17) carries to solutions written for the same questions by another collection
(gsmplus_sol.jsonl from ood_problems.py).

    python3 scripts/eval_nll.py --model ckpt/mid12_s0 --file math_scratch/gsmplus_sol.jsonl --out eval
"""

import argparse
import json
import os

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="an exported checkpoint directory")
ap.add_argument("--file", required=True, help="jsonl with prompt, solution and optionally answer")
ap.add_argument("--out", default=".")
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--device", default="cuda")
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.model)
eos = tok.eos_token_id
rows = [json.loads(l) for l in open(args.file)][: args.limit or None]
enc = [(tok(r["prompt"])["input_ids"], tok(r["solution"])["input_ids"] + [eos]) for r in rows]
by_len = sorted(range(len(enc)), key=lambda i: len(enc[i][0]) + len(enc[i][1]))

model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(args.device).eval()
per = [0.0] * len(enc)
with torch.no_grad():
    for i in range(0, len(by_len), args.bs):
        idx = by_len[i:i + args.bs]
        seqs = [[eos] + enc[j][0] + enc[j][1] for j in idx]
        x = torch.full((len(seqs), max(len(q) for q in seqs)), eos, dtype=torch.long, device=args.device)
        for k, q in enumerate(seqs):
            x[k, :len(q)] = torch.tensor(q, device=args.device)
        with torch.autocast(args.device, dtype=torch.bfloat16):
            logits = model(x[:, :-1], use_cache=False).logits
        for k, j in enumerate(idx):
            n, start = len(enc[j][1]), len(enc[j][0]) + 1
            per[j] = F.cross_entropy(logits[k, start - 1:start - 1 + n].float(), x[k, start:start + n]).item()

name = os.path.basename(os.path.normpath(args.model))
stem = os.path.splitext(os.path.basename(args.file))[0]
os.makedirs(args.out, exist_ok=True)
with open(f"{args.out}/{name}.{stem}.nll.jsonl", "w") as f:
    for r, v in zip(rows, per):
        f.write(json.dumps({"nll": round(v, 4), "type": r.get("type", ""), "answer": r.get("answer", "")}) + "\n")
rec = {"model": name, "file": stem, "n": len(per), "nll": round(sum(per) / len(per), 4)}
json.dump(rec, open(f"{args.out}/{name}.{stem}.nll.json", "w"))
print(json.dumps(rec), flush=True)
