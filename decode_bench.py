"""Decode throughput, and whether a copied block is really the same model.

A stack that repeats the *same* layer modules cannot use the KV cache: both
passes carry the same layer_idx and write to the same cache slot. The proposed
fix is to deep-copy the block (same weights, distinct layer_idx). That fix is
only valid if the copy computes the same thing, so this checks it explicitly
before timing anything.

    python3 decode_bench.py /data/wangyue/models/SmolLM2-1.7B 9 17
"""

import copy
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def fresh(model_dir):
    m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    return m, list(m.model.layers)


def reindex(layers):
    for i, l in enumerate(layers):
        if hasattr(l, "layer_idx"):
            l.layer_idx = i
        if hasattr(l, "self_attn") and hasattr(l.self_attn, "layer_idx"):
            l.self_attn.layer_idx = i


def install(m, seq):
    types = getattr(m.config, "layer_types", None)
    m.model.layers = torch.nn.ModuleList(seq)
    m.config.num_hidden_layers = len(seq)
    if types:
        m.config.layer_types = [types[i] for i in range(len(seq))]


def prompt():
    torch.manual_seed(0)
    return torch.randint(0, 1000, (1, 64), device="cuda")


@torch.no_grad()
def last_logits(m):
    # use_cache=False: a plain forward would otherwise build a cache, and with a
    # repeated stack that cache is exactly the thing under test
    return m(prompt(), use_cache=False).logits[0, -1].float()


@torch.no_grad()
def greedy_ids(m, use_cache, n_new=32):
    out = m.generate(prompt(), max_new_tokens=n_new, min_new_tokens=n_new,
                     do_sample=False, use_cache=use_cache, pad_token_id=0)
    return out[0, 64:].tolist()


@torch.no_grad()
def decode_tps(m, use_cache, n_new=128):
    kw = dict(do_sample=False, use_cache=use_cache, min_new_tokens=n_new,
              max_new_tokens=n_new, pad_token_id=0)
    m.generate(prompt(), **{**kw, "min_new_tokens": 8, "max_new_tokens": 8})
    torch.cuda.synchronize()
    t = time.time()
    m.generate(prompt(), **kw)
    torch.cuda.synchronize()
    return n_new / (time.time() - t)


def main():
    model_dir, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    AutoTokenizer.from_pretrained(model_dir)
    n = len(fresh(model_dir)[1])

    m, base = fresh(model_dir)
    t_dense = decode_tps(m, True)
    ids_dense = greedy_ids(m, True)
    del m

    m, base = fresh(model_dir)
    shared = base[:lo] + base[lo:hi] * 2 + base[hi:]
    install(m, shared)
    l_shared = last_logits(m)
    reindex(shared)
    l_shared_reidx = last_logits(m)
    ids_shared_nc = greedy_ids(m, False)
    t_shared_nc = decode_tps(m, False)
    try:
        ids_shared_c = greedy_ids(m, True)
    except Exception as ex:                                   # noqa: BLE001
        ids_shared_c = f"error: {type(ex).__name__}"
    del m

    m, base = fresh(model_dir)
    copies = [copy.deepcopy(l) for _ in range(2) for l in base[lo:hi]]
    install(m, base[:lo] + copies + base[hi:])
    l_copy = last_logits(m)
    reindex(m.model.layers)
    l_copy_reidx = last_logits(m)
    ids_copy_c = greedy_ids(m, True)
    t_copy_c = decode_tps(m, True)
    del m

    print(f"stack: dense {n} passes, looped {n + hi - lo} passes")
    print(f"logits  shared vs shared-reindexed   max diff {(l_shared - l_shared_reidx).abs().max().item():.4f}")
    print(f"logits  shared vs copied             max diff {(l_shared - l_copy).abs().max().item():.4f}")
    print(f"logits  shared vs copied-reindexed   max diff {(l_shared - l_copy_reidx).abs().max().item():.4f}")
    print(f"greedy 32 tokens, shared no-cache vs copied+cache: {ids_shared_nc == ids_copy_c}")
    if ids_shared_nc != ids_copy_c:
        first = next((i for i, (x, y) in enumerate(zip(ids_shared_nc, ids_copy_c)) if x != y), None)
        print(f"  first differing position: {first}")
    print(f"greedy 32 tokens, shared WITH cache (collision?): {ids_shared_c if isinstance(ids_shared_c, str) else ids_shared_c == ids_shared_nc}")
    for name, v in (("dense, cache", t_dense), ("shared loop, no cache", t_shared_nc),
                    ("copied loop, cache", t_copy_c)):
        print(f"{name:24s} {v:7.1f} tok/s  ({v / t_dense:.2f}x dense)")


if __name__ == "__main__":
    main()
