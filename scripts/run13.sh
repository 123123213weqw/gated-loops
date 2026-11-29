#!/bin/bash
# Decisive adaptive-depth test: 4 loops always available, mixed hop counts.
# The gate decides per sample how many loops to actually execute.
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/loopgate
BASE="--steps 12000 --eval_every 2000 --bs 256 --tasks copy,ptr --aux_mode last \
      --hops_schedule --hops_max_train 3 --fixed_L 4 --d 256 --ffn 1024 \
      --heads 8 --rope"
SKIP="$BASE --variant loop_gated --skip --rot_bias 1.0 --gate_lr_mult 10 --gate_wd 0"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" -u loopgate.py --tag "$tag" --out "$OUT" "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue13.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue13.status"
( run 0 d_skip_p00 $SKIP --gate_penalty 0.0 --seed 0 ) &
( run 1 d_skip_p01 $SKIP --gate_penalty 0.1 --seed 0 ) &
( run 2 d_skip_p03 $SKIP --gate_penalty 0.3 --seed 0 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue13.status"
