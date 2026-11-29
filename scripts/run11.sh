#!/bin/bash
# Adaptive compute: the rotation angle gates whether a token runs the loop at
# all (straight-through hard mask). Metric is accuracy vs executed fraction.
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/loopgate
BASE="--steps 12000 --eval_every 1000 --bs 256 --tasks copy,ptr --aux_mode last \
      --hops_schedule --L_ge_hops --d 256 --ffn 1024 --heads 8 --rope \
      --hops_max_train 2"
SKIP="$BASE --variant loop_gated --skip --rot_bias 1.0 --gate_lr_mult 10 --gate_wd 0"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" -u loopgate.py --tag "$tag" --out "$OUT" "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue11.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue11.status"
( run 0 r10_skip_p01 $SKIP --gate_penalty 0.1 --seed 0 ) &
( run 1 r10_skip_p03 $SKIP --gate_penalty 0.3 --seed 0 ) &
( run 2 r10_skip_p00 $SKIP --gate_penalty 0.0 --seed 0 ) &
wait
( run 0 r10_fixed $BASE --variant loop_fixed --seed 0 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue11.status"
