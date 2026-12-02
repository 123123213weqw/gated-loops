"""Sample the model's own thinking traces for GSM8K training problems.

Keep only traces whose final answer is right. HF `generate` costs about 60 ms
per decode step on this machine; this is a tight decode loop around the model's
own forward with a KV cache, which is several times faster at batch 64.

    python3 gen_traces_fast.py --n 4000 --out /data/wangyue/runs/gsm8k2/traces.jsonl
"""

import argparse
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import gsm8k as G


@torch.no_grad()
def sample(model, tok, prompts, max_new, temperature, top_p, top_k):
    dev = "cuda"
    enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
    ids, amask = enc["input_ids"], enc["attention_mask"]
    pos = (amask.cumsum(-1) - 1).clamp(min=0)
    # only the last position's logits are used; without this the model applies
    # the output projection to every prompt position (49 GB for 24 x 3600 tokens)
    out = model(input_ids=ids, attention_mask=amask, position_ids=pos, use_cache=True,
                logits_to_keep=1)
    past, logits = out.past_key_values, out.logits[:, -1].float()
    b = ids.size(0)
    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    done = torch.zeros(b, dtype=torch.bool, device=dev)
    steps = []
    for _ in range(max_new):
        if temperature > 0:
            topv, topi = torch.topk(logits / temperature, top_k, dim=-1)
            probs = torch.softmax(topv, -1)
            drop = probs.cumsum(-1) - probs > top_p          # HF's top-p rule
            nxt = topi.gather(-1, torch.multinomial(torch.softmax(topv.masked_fill(drop, float("-inf")), -1), 1))
        else:
            nxt = logits.argmax(-1, keepdim=True)
        nxt = nxt.long()
        nxt = torch.where(done.unsqueeze(1), torch.full_like(nxt, pad), nxt)
        steps.append(nxt)
        done |= nxt.squeeze(1) == eos
        if bool(done.all()):
            break
        pos = torch.cat([pos, pos[:, -1:] + 1], 1)
        amask = torch.cat([amask, (~done).long().unsqueeze(1)], 1)
        logits = model(input_ids=nxt, attention_mask=amask,
                       position_ids=pos[:, -1:], past_key_values=past,
                       use_cache=True).logits[:, -1].float()
    return torch.cat(steps, 1)                                # [B, steps]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/wangyue/models/loopgate_qwen3-1.7b")
    ap.add_argument("--data", default="/data/wangyue/datasets/gsm8k/train.parquet")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=64)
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

    kept = tried = ntok = capped = 0
    t0 = time.time()
    with open(args.out, "w") as f:
        for i in range(0, len(data), args.bs):
            chunk = data[i:i + args.bs]
            torch.manual_seed(args.seed + i)
            gen = sample(model, tok, [G.chat(tok, q, None, None, True) for q, _, _ in chunk],
                         args.max_new_tokens, args.temperature, 0.95, 20)
            texts = tok.batch_decode(gen, skip_special_tokens=True)
            for (q, _, gold), row, text in zip(chunk, gen.tolist(), texts):
                g = [t for t in row if t != tok.pad_token_id]
                if g and g[-1] == tok.eos_token_id:      # the end token is added back at train time
                    g = g[:-1]
                tried += 1
                ntok += len(g)
                capped += int(len(g) >= args.max_new_tokens)
                nums = G.NUM.findall(text.split("\\boxed")[-1]) or G.NUM.findall(text)
                pred = nums[-1].replace(",", "").rstrip(".") if nums else ""
                if pred == gold and 0 < len(g) < args.max_new_tokens:
                    kept += 1
                    f.write(json.dumps({"q": q, "gen_ids": g, "n": len(g)}) + "\n")
            f.flush()
            done = min(i + args.bs, len(data))
            print(f"  {done}/{len(data)}  kept {kept} ({kept / tried:.3f})  "
                  f"mean tokens {ntok / tried:.0f}  capped {capped}  "
                  f"{(time.time() - t0) / 60:.1f}min", flush=True)
    print(json.dumps({"tried": tried, "kept": kept, "rate": round(kept / tried, 4),
                      "mean_tokens": round(ntok / tried, 1), "capped": capped,
                      "min": round((time.time() - t0) / 60, 1)}), flush=True)


if __name__ == "__main__":
    main()
