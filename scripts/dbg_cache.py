"""Why does a looped Qwen3 stack still collide in the KV cache after copying?"""
import copy
import sys
import traceback

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import gsm8k as G
import sft_think as S

m = sys.argv[1]
tok = AutoTokenizer.from_pretrained(m)
model, tok = S.build(m, 10, 20, 2, dtype=torch.bfloat16)
model.cuda().eval()
ids = tok(G.chat(tok, "What is 17*23?", None, None, True), return_tensors="pt").input_ids.cuda()
print("prompt tokens", ids.shape[1])


def idxs():
    return [l.self_attn.layer_idx for l in model.model.layers]


with torch.no_grad():
    print("shared stack, plain forward ok:", model(ids, use_cache=False).logits.shape)
S.to_copies(model)
print("layer_idx after to_copies:", idxs())
print("distinct modules:", len({id(l) for l in model.model.layers}))
for use_cache in (False, True):
    try:
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=8, min_new_tokens=8, do_sample=False,
                                 pad_token_id=0, use_cache=use_cache)
        print(f"copies generate use_cache={use_cache}: ok", out[0, ids.shape[1]:].tolist())
    except Exception:                                   # noqa: BLE001
        print(f"copies generate use_cache={use_cache}: FAILED")
        traceback.print_exc(limit=2)
with torch.no_grad():
    out = model.generate(ids, max_new_tokens=8, min_new_tokens=8, do_sample=False,
                         pad_token_id=0, use_cache=True, return_dict_in_generate=True)
print("cache layers used:", len(out.past_key_values.layers) if hasattr(out.past_key_values, "layers") else "?")
