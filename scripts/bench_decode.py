"""How fast is one greedy decode step, in each dtype and batch size?

Evaluation is the expensive part of a GSM8K run: in float32, 200 problems take
48-66 minutes to decode, more than the fine-tuning itself. This times the
sampler on a batch of long prompts, where attention over the cache costs what
it costs in a real run.

    python3 scripts/bench_decode.py --model /data/wangyue/models/loopgate_qwen3-1.7b
"""

import argparse
import sys
import time

import torch

sys.path.insert(0, "/data/wangyue/code/loopgate")
import gen_traces_fast as GTF  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/data/wangyue/models/loopgate_qwen3-1.7b")
ap.add_argument("--filler", type=int, default=3600, help="prompt tokens per sequence")
ap.add_argument("--steps", type=int, default=40)
ap.add_argument("--batch", type=int, nargs="*", default=[24, 48])
ap.add_argument("--dtype", nargs="*", default=["float32", "bfloat16"])
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.model)
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
prompt = " ".join(["the"] * args.filler)
print(f"{'dtype':10s} {'batch':>5s} {'ms/step':>8s} {'tok/s':>8s} {'peak GB':>8s}")
for dt in args.dtype:
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, dt)).cuda().eval()
    for bs in args.batch:
        prompts = [prompt] * bs
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        try:
            t0 = time.time()
            gen = GTF.sample(model, tok, prompts, args.steps, 0.0, 1.0, 1)
            torch.cuda.synchronize()
            dt_s = time.time() - t0
        except torch.OutOfMemoryError:
            print(f"{dt:10s} {bs:5d}   does not fit", flush=True)
            torch.cuda.empty_cache()
            continue
        n = (gen != tok.pad_token_id).float().sum().item()
        print(f"{dt:10s} {bs:5d} {1000 * dt_s / args.steps:8.1f} {n / dt_s:8.0f} "
              f"{torch.cuda.max_memory_allocated() / 1e9:8.1f}", flush=True)
        del gen
        torch.cuda.empty_cache()
    del model
    torch.cuda.empty_cache()
