"""Fine-tune on the model's own thinking traces, dense or looped, then measure.

Both arms see the same traces (gen_traces.py), the same FLOPs, and a low
learning rate. The loss covers generated tokens only. GSM8K test is then
scored with a 3072-token budget for accuracy and for how many tokens the model
emits, which is the trade a loop is supposed to improve.

Training a looped arm uses one shared block (gradients accumulate across
passes). For generation the trained block is deep-copied per pass with its own
layer_idx, which makes the KV cache usable; `--check_cache` verifies that this
reproduces the shared no-cache generation.

    python3 sft_think.py --variant dense --steps 300 --tag t_dense
    python3 sft_think.py --variant loop  --steps 221 --tag t_loop
    python3 sft_think.py --variant loop  --zero_shot --tag zs_loop     # no training
"""

import argparse
import copy
import gc
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import gen_traces_fast as GTF
import gsm8k as G


def build(model_dir, lo, hi, loops, dtype=torch.float32):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
    base = list(model.model.layers)
    if loops > 1:
        model.model.layers = torch.nn.ModuleList(
            base[:lo] + base[lo:hi] * loops + base[hi:])
        model.config.num_hidden_layers = len(model.model.layers)
        types = getattr(model.config, "layer_types", None)
        if types:
            model.config.layer_types = (list(types[:lo]) + list(types[lo:hi]) * loops
                                        + list(types[hi:]))
    model._parts = (base[:lo], base[lo:hi], base[hi:], loops)
    return model, tok


def to_copies(model):
    """replace the shared block by deep copies, one per pass, and renumber every
    position in the stack: the KV cache is indexed by layer_idx, so the coda's
    original numbers would otherwise collide with the second pass's"""
    pre, mid, post, loops = model._parts
    seq = pre + [copy.deepcopy(l) for _ in range(loops) for l in mid] + post
    for i, l in enumerate(seq):
        for mod in l.modules():
            if hasattr(mod, "layer_idx"):
                mod.layer_idx = i
    model.model.layers = torch.nn.ModuleList(seq)


def step_loss(model, ids, w, amp=True):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        logits = model(ids, use_cache=False).logits
    sl = logits[:, :-1].float()
    ce = F.cross_entropy(sl.reshape(-1, sl.size(-1)), ids[:, 1:].reshape(-1),
                         reduction="none")
    wm = w[:, 1:].reshape(-1)
    return (ce * wm).sum() / wm.sum()


@torch.no_grad()
def held_out(model, val):
    """(mean, one value per trace) loss on generated tokens of traces never trained on.

    The per-trace values are what makes a paired comparison possible between two
    runs that held out the same traces."""
    if not val:
        return float("nan"), []
    model.eval()
    per = [step_loss(model, ids.view(1, -1).cuda(), w.view(1, -1).cuda()).item()
           for ids, w in val]
    return sum(per) / len(per), per


def export(model, tok, path):
    """write the model as a plain HF checkpoint: the block copied once per pass,
    every position its own, in bfloat16. Nothing in the files says "loop", so
    any inference engine can load it."""
    cfg = copy.deepcopy(model.config)
    cfg.num_hidden_layers = len(model.model.layers)
    out = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    sd = {k: v.detach().to("cpu", torch.bfloat16) for k, v in model.state_dict().items()}
    missing, unexpected = out.load_state_dict(sd, strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
    out.save_pretrained(path)
    tok.save_pretrained(path)
    del out, sd


@torch.no_grad()
def evaluate(model, tok, data, max_new, gen_bs, use_cache=True):
    """greedy decoding through the fast sampler: HF generate is ~60 ms per step"""
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    correct = ntok = trunc = 0
    for i in range(0, len(data), gen_bs):
        chunk = data[i:i + gen_bs]
        prompts = [G.chat(tok, q, None, None, True) for q, _, _ in chunk]
        gen = GTF.sample(model, tok, prompts, max_new, 0.0, 1.0, 1)
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for (q, _, gold), row, text in zip(chunk, gen.tolist(), texts):
            n = sum(1 for t in row if t != tok.pad_token_id)
            ntok += n
            trunc += int(n >= max_new)
            nums = G.NUM.findall(text.split("\\boxed")[-1]) or G.NUM.findall(text)
            pred = nums[-1].replace(",", "").rstrip(".") if nums else ""
            correct += int(pred == gold)
        done = min(i + gen_bs, len(data))
        print(f"    {done}/{len(data)}  acc {correct / done:.3f}  "
              f"tok {ntok / done:.0f}  capped {trunc}", flush=True)
    return {"n": len(data), "acc": round(correct / len(data), 4),
            "mean_tokens": round(ntok / len(data), 1), "capped": trunc}


@torch.no_grad()
def same_tokens(model, tok, q, n=24):
    ids = tok(G.chat(tok, q, None, None, True), return_tensors="pt").input_ids.cuda()
    kw = dict(max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=0)
    a = model.generate(ids, use_cache=False, **kw)[0, ids.shape[1]:].tolist()
    b = model.generate(ids, use_cache=True, **kw)[0, ids.shape[1]:].tolist()
    return a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/wangyue/models/loopgate_qwen3-1.7b")
    ap.add_argument("--variant", default="dense", choices=["dense", "loop"])
    ap.add_argument("--lo", type=int, default=10)
    ap.add_argument("--hi", type=int, default=20)
    ap.add_argument("--loops", type=int, default=2)
    ap.add_argument("--traces", default="/data/wangyue/runs/gsm8k2/traces.jsonl")
    ap.add_argument("--test", default="/data/wangyue/datasets/gsm8k/test.parquet")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--max_len", type=int, default=2560)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--max_new_tokens", type=int, default=3072)
    ap.add_argument("--gen_bs", type=int, default=16)
    ap.add_argument("--zero_shot", action="store_true")
    ap.add_argument("--thinking", type=int, default=1,
                    help="0 prompts for code only; the prompt must match how the traces were made")
    ap.add_argument("--val_traces", type=int, default=200)
    ap.add_argument("--val_every", type=int, default=50)
    ap.add_argument("--val_log", default="", help="jsonl of {step, per-trace held-out losses}")
    ap.add_argument("--export_at", default="", help="steps at which to write an HF checkpoint, e.g. 350,400")
    ap.add_argument("--export_dir", default="")
    ap.add_argument("--optim", default="adamw", choices=["adamw", "adafactor"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", default="/data/wangyue/runs/gsm8k2/think_results.jsonl")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    loops = 1 if args.variant == "dense" else args.loops
    model, tok = build(args.model, args.lo, args.hi, loops)
    test = G.load_gsm8k(args.test)[:args.limit]

    if not args.zero_shot:
        rows = [json.loads(l) for l in open(args.traces)]
        ex, pid = [], []
        for r in rows:
            p = tok(G.chat(tok, r["q"], None, None, bool(args.thinking)),
                    add_special_tokens=False).input_ids
            ids = p + r["gen_ids"] + [tok.eos_token_id]
            if len(ids) <= args.max_len:
                w = [0.0] * len(p) + [1.0] * (len(r["gen_ids"]) + 1)
                ex.append((torch.tensor(ids), torch.tensor(w)))
                pid.append(r.get("id"))
        rng = random.Random(args.seed)
        n_val = min(args.val_traces, len(ex) // 5)
        if pid and pid[0] is not None:
            # several traces of one problem: hold out whole problems, or the
            # held-out loss would be measured on solutions to problems in training
            groups = sorted({g for g in pid if g is not None})
            rng.shuffle(groups)
            held, n = set(), 0
            for g in groups:
                if n >= n_val:
                    break
                held.add(g)
                n += pid.count(g)
            val = [e for e, g in zip(ex, pid) if g in held]
            ex = [e for e, g in zip(ex, pid) if g not in held]
            n_val = len(val)
            rng.shuffle(ex)
        else:
            # one trace per problem: this is the split the GSM8K runs used
            rng.shuffle(ex)
            val, ex = ex[:n_val], ex[n_val:]
        print(f"[{args.tag}] {len(rows)} traces, {len(ex)} to train on, {n_val} held out, "
              f"{len(model.model.layers)} passes", flush=True)

        model.cuda()
        vlog = open(args.val_log, "a") if args.val_log else None
        export_at = {int(x) for x in args.export_at.split(",") if x}

        def validate(step):
            model.eval()
            mean, per = held_out(model, val)
            print(f"  held-out loss at step {step}: {mean:.4f}", flush=True)
            if vlog:
                vlog.write(json.dumps({"step": step, "val": {"heldout": round(mean, 4)},
                                       "per": [round(x, 5) for x in per]}) + "\n")
                vlog.flush()
            model.train()
            last["mean"] = mean
            return mean

        last = {"mean": float("nan")}
        val_before = validate(0)
        model.train()
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        if args.optim == "adamw":
            # Adafactor's first steps are far too large for fine-tuning on the
            # model's own outputs: the loss on its own traces jumps from 0.17 to
            # 0.27 (lr 3e-5) or 0.58 (lr 1e-4) within twenty steps.
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                    betas=(0.9, 0.95), weight_decay=0.0, fused=True)
        else:
            from transformers.optimization import Adafactor
            opt = Adafactor(model.parameters(), lr=args.lr, scale_parameter=False,
                            relative_step=False, warmup_init=False, weight_decay=0.0)
            opt.clip_threshold = 1.0
        def lr_lambda(s):
            if s < args.warmup:
                return (s + 1) / args.warmup
            p = min(1.0, s / args.steps)
            return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        cursor, run, t0 = 0, 0.0, time.time()
        for step in range(1, args.steps + 1):
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for _ in range(args.accum):
                ids, w = ex[cursor % len(ex)]
                cursor += 1
                loss = step_loss(model, ids.view(1, -1).cuda(), w.view(1, -1).cuda())
                (loss / args.accum).backward()
                tot += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += tot / args.accum
            if step % args.val_every == 0 or step == args.steps:
                validate(step)
            if step in export_at:
                path = os.path.join(args.export_dir, f"{args.tag}_s{step}")
                export(model, tok, path)
                print(f"  exported {path}", flush=True)
            if step % 20 == 0 or step == args.steps:
                print(f"  step {step:4d} loss {run / (20 if step % 20 == 0 else step % 20):.4f} "
                      f"{(time.time() - t0) / 60:.1f}min", flush=True)
                run = 0.0
        val_after = last["mean"] if args.steps % args.val_every == 0 else validate(args.steps)
        if vlog:
            vlog.close()
        # free the optimizer state before decoding: AdamW's moments are 13 GB,
        # which the sampler's KV cache cannot share on a 46 GB card
        del opt, sched
        gc.collect()
        torch.cuda.empty_cache()

    rec = {"tag": args.tag, "variant": args.variant, "loops": loops,
           "lo": args.lo, "hi": args.hi, "passes": len(model.model.layers),
           "steps": 0 if args.zero_shot else args.steps, "seed": args.seed,
           "n_train": None if args.zero_shot else len(ex),
           "n_val": None if args.zero_shot else n_val,
           "heldout": None if args.zero_shot else [round(val_before, 4), round(val_after, 4)]}
    # --limit 0 skips the in-process decode: it runs at about 150 tokens a second,
    # so accuracy is measured afterwards with eval_gsm_vllm.py on the exported files
    if args.limit > 0:
        model.eval()
        use_cache = True
        if loops > 1:
            to_copies(model)
            ok = same_tokens(model, tok, test[0][0])
            print(f"[{args.tag}] copies+cache match shared no-cache on 24 tokens: {ok}", flush=True)
        model.cuda()
        t0 = time.time()
        res = evaluate(model, tok, test, args.max_new_tokens, args.gen_bs, use_cache)
        rec.update(eval_min=round((time.time() - t0) / 60, 1), **res)
    print(json.dumps(rec), flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
