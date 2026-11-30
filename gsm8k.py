#!/usr/bin/env python3
"""Does looping help a *thinking* model on a task that needs serial reasoning?

GSM8K fine-tuning + generation eval. Reports answer accuracy and how many
tokens the model emits, which is the axis GLM-5.4 claims to win on (shorter
reasoning traces for the same accuracy).

    # dense baseline
    python3 gsm8k.py --variant dense --steps 1000 --tag dense_s0
    # middle block looped twice, same FLOPs
    python3 gsm8k.py --variant loop --steps 737 --tag loop_s0
    # evaluate a saved run
    python3 gsm8k.py --eval_only --ckpt runs/gsm8k/dense_s0.pt --tag dense_s0
"""

import argparse
import json
import os
import re
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def load_gsm8k(path):
    import pyarrow.parquet as pq

    rows = pq.read_table(path).to_pylist()
    out = []
    for r in rows:
        ans = r["answer"]
        m = ans.rsplit("####", 1)
        gold = m[1].strip().replace(",", "") if len(m) == 2 else ""
        out.append((r["question"], ans, gold))
    return out


class ScaleGate(torch.nn.Module):
    """GLM-style progressive write-back: h <- h + g * (layer(h) - h)."""

    def __init__(self, d, bias=4.0):
        super().__init__()
        self.ln = torch.nn.LayerNorm(d, elementwise_affine=False)
        self.proj = torch.nn.Linear(d, d)
        torch.nn.init.zeros_(self.proj.weight)
        torch.nn.init.constant_(self.proj.bias, bias)

    def forward(self, h):
        return torch.sigmoid(self.proj(self.ln(h)))


def attach_gates(model, loop_start, loop_end, bias=4.0, dtype=None):
    """register write-back gates on the looped block; returns (module, handles)"""
    d = model.config.hidden_size
    ref = next(model.parameters())
    gates = ScaleGate(d, bias).to(device=ref.device,
                                  dtype=dtype or ref.dtype)
    handles = []
    for i, layer in enumerate(model.model.layers[loop_start:loop_end]):
        def hook(mod, inp, out, _i=i):
            h_in = inp[0]
            h_out = out[0] if isinstance(out, tuple) else out
            g = gates(h_in)
            new = h_in + g * (h_out - h_in)
            return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
        handles.append(layer.register_forward_hook(hook))
    return gates, handles


def build(model_dir, loop_start, loop_end, loops, dtype=torch.float32):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
    base = list(model.model.layers)
    if loop_end > loop_start:
        types = getattr(model.config, "layer_types", None)
        model.model.layers = torch.nn.ModuleList(
            base[:loop_start] + base[loop_start:loop_end] * loops + base[loop_end:])
        model.config.num_hidden_layers = len(model.model.layers)
        if types:
            model.config.layer_types = (list(types[:loop_start])
                                        + list(types[loop_start:loop_end]) * loops
                                        + list(types[loop_end:]))
    return model, tok


def chat(tok, question, answer=None, thinking=True):
    msgs = [{"role": "user", "content": question}]
    if answer is None:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=thinking)
    # Qwen3 expects the reasoning inside <think> tags. GSM8K answers carry the
    # chain of thought untagged, so put it inside the tags or the model learns
    # to emit an empty think block and stops reasoning altogether.
    content = answer
    if thinking and "####" in answer:
        cot, final = answer.rsplit("####", 1)
        content = f"<think>\n{cot.strip()}\n</think>\n\n#### {final.strip()}"
    msgs.append({"role": "assistant", "content": content})
    return tok.apply_chat_template(msgs, tokenize=False, enable_thinking=thinking)


def train(args, dev):
    model, tok = build(args.model, args.loop_start, args.loop_end, args.loops)
    model.to(dev).train()
    gates, handles = (None, [])
    if args.variant == "gate":
        gates, handles = attach_gates(model, args.loop_start, args.loop_end)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    data = load_gsm8k(os.path.join(args.data_dir, "train.parquet"))
    texts = [chat(tok, q, a, args.thinking) for q, a, _ in data]
    enc = [tok(t, add_special_tokens=False).input_ids[:args.max_len] for t in texts]
    print(f"[{args.tag}] {len(enc)} examples, median len "
          f"{sorted(len(e) for e in enc)[len(enc)//2]}, passes "
          f"{len(model.model.layers)}", flush=True)

    from transformers.optimization import Adafactor
    params = list(model.parameters()) + (list(gates.parameters()) if gates else [])
    opt = Adafactor(params, lr=args.lr, scale_parameter=False,
                    relative_step=False, warmup_init=False, weight_decay=0.01)
    opt.clip_threshold = 1.0

    gen = torch.Generator().manual_seed(args.seed)
    t0 = time.time()
    run = 0.0
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(enc), (args.bs,), generator=gen).tolist()
        batch = [enc[i] for i in idx]
        m = max(len(b) for b in batch)
        ids = torch.full((len(batch), m), tok.pad_token_id or 0, dtype=torch.long)
        for i, b in enumerate(batch):
            ids[i, :len(b)] = torch.tensor(b)
        ids = ids.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
            logits = model(ids).logits
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                   ids[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        run += loss.item()
        if step % 100 == 0:
            print(f"  step {step:4d} loss {run/100:.4f} {(time.time()-t0)/60:.1f}min",
                  flush=True)
            run = 0.0
    for h in handles:
        h.remove()
    torch.save({"state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "gate": {k: v.detach().cpu() for k, v in gates.state_dict().items()}
                        if gates else None,
                "loop_start": args.loop_start, "loop_end": args.loop_end,
                "loops": args.loops, "tag": args.tag}, args.ckpt)
    print(f"[{args.tag}] saved {args.ckpt}", flush=True)


@torch.no_grad()
def run_eval(model, tok, data, args, dev, depth_label, loops):
    """batched generation; left padding so every sequence ends at the answer"""
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    correct, ntokens = 0, 0
    bs = args.gen_bs
    for i in range(0, len(data), bs):
        chunk = data[i:i + bs]
        prompts = [chat(tok, q, None, args.thinking) for q, _, _ in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
        # Weight-shared layers carry a fixed layer_idx, so two passes of the
        # same module collide in the KV cache. Disable it when the stack is
        # repeated; accuracy is unaffected, only speed.
        out = model.generate(**enc, max_new_tokens=args.max_new_tokens,
                             do_sample=False, pad_token_id=tok.pad_token_id,
                             use_cache=(loops == 1))
        new = out[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(new, skip_special_tokens=True)
        for (q, _, gold), text in zip(chunk, texts):
            nums = NUM.findall(text.split("\\boxed")[-1]) or NUM.findall(text)
            pred = nums[-1].replace(",", "").rstrip(".") if nums else ""
            correct += int(pred == gold)
            ntokens += len(tok(text, add_special_tokens=False).input_ids)
        done = min(i + bs, len(data))
        print(f"    [{depth_label}] {done}/{len(data)} acc {correct/done:.3f} "
              f"tok {ntokens/done:.0f}", flush=True)
    tok.padding_side = old_side
    return correct / len(data), ntokens / len(data)


def evaluate(args, dev):
    data = load_gsm8k(os.path.join(args.data_dir, "test.parquet"))[:args.limit]
    depths = [int(x) for x in str(args.eval_depths).split(",") if x.strip()]
    ckpt = torch.load(args.ckpt, map_location="cpu") if os.path.exists(args.ckpt) else {}
    is_loop = args.loop_end > args.loop_start

    for depth in depths:
        if not is_loop:
            depth_loops = 1
        else:
            depth_loops = depth          # effective passes over the middle block
        model, tok = build(args.model, args.loop_start, args.loop_end, depth_loops,
                           dtype=torch.bfloat16)
        if ckpt.get("state"):
            model.load_state_dict(ckpt["state"], strict=False)
        model.to(dev).eval()
        gates, handles = (None, [])
        if args.variant == "gate" and ckpt.get("gate"):
            gates, handles = attach_gates(model, args.loop_start, args.loop_end,
                                          dtype=next(model.parameters()).dtype)
            gates.load_state_dict(ckpt["gate"])
        acc, mtok = run_eval(model, tok, data, args, dev,
                             f"L={depth_loops}", depth_loops)
        rec = {"tag": args.tag, "variant": args.variant, "n": len(data),
               "loops": depth_loops, "passes": len(model.model.layers),
               "acc": round(acc, 4), "mean_new_tokens": round(mtok, 1)}
        print(json.dumps(rec), flush=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        for h in handles:
            h.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/wangyue/models/Qwen_Qwen3-1.7B")
    ap.add_argument("--data_dir", default="/data/wangyue/datasets/gsm8k")
    ap.add_argument("--out_dir", default="/data/wangyue/runs/gsm8k")
    ap.add_argument("--variant", default="dense", choices=["dense", "loop", "gate"])
    ap.add_argument("--loop_start", type=int, default=10)
    ap.add_argument("--loop_end", type=int, default=20)
    ap.add_argument("--loops", type=int, default=2)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max_len", type=int, default=768)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--thinking", action="store_true", default=True)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--eval_depths", default="2", help="comma list, only for looped runs")
    ap.add_argument("--gen_bs", type=int, default=12, help="generation batch size")
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    args.ckpt = os.path.join(args.out_dir, f"{args.tag}.pt")
    args.out = os.path.join(args.out_dir, "results.jsonl")
    if args.variant == "dense":
        args.loop_start = args.loop_end = 0
    dev = "cuda"
    torch.manual_seed(args.seed)
    if args.eval_only:
        evaluate(args, dev)
    else:
        train(args, dev)
        evaluate(args, dev)


if __name__ == "__main__":
    main()
