#!/bin/bash
# Depth-axis encoding under RoPE: none vs additive step embedding vs state rotation.
# All runs use RoPE on the token axis so the only difference is how the loop
# index is presented.  Two seeds each -- the synthetic hop3 result is noisy.
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/loopgate
COMMON="--steps 6000 --eval_every 500 --bs 256 --tasks copy,ptr --aux_mode last \
        --hops_schedule --L_ge_hops --d 256 --ffn 1024 --heads 8 \
        --variant loop_fixed --rope"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" -u loopgate.py --tag "$tag" --out "$OUT" $COMMON "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue8.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue8.status"
( run 0 r8_rope_s0 --seed 0
  run 0 r8_rope_s1 --seed 1 ) &
( run 1 r8_add_s0 --step_emb sine --seed 0
  run 1 r8_add_s1 --step_emb sine --seed 1 ) &
( run 2 r8_rot_s0 --loop_rot state --seed 0
  run 2 r8_rot_s1 --loop_rot state --seed 1 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue8.status"
