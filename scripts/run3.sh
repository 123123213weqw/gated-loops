#!/bin/bash
# Round 3: curriculum + L >= hops, wider model.  Goal: get multi-hop to learn
# at all, then compare gated / fixed / plain on extrapolation past L=4.
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/loopgate
COMMON="--steps 6000 --eval_every 500 --bs 256 --tasks copy,ptr --aux_mode last \
        --hops_schedule --L_ge_hops --d 256 --ffn 1024 --heads 8"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" -u loopgate.py --tag "$tag" --out "$OUT" $COMMON "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue3.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue3.status"
( run 0 r3_gate --variant loop_gated --b_init -2 --seed 0 ) &
( run 1 r3_fixed --variant loop_fixed --seed 0 ) &
( run 2 r3_plain --variant plain --seed 0 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue3.status"
