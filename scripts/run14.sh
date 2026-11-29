#!/bin/bash
# Does the compute price delay the 3-hop phase change or lock it out?
# 12000 -> 24000 steps, with checkpoints every 1000 so the transition step
# is visible. Also tests whether 4-hop has its own transition.
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/loopgate
BASE="--steps 24000 --eval_every 1000 --bs 256 --tasks copy,ptr --aux_mode last \
      --hops_schedule --hops_max_train 4 --fixed_L 6 --d 256 --ffn 1024 \
      --heads 8 --rope"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" -u loopgate.py --tag "$tag" --out "$OUT" "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue14.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue14.status"
SKIP="$BASE --variant loop_gated --skip --rot_bias 1.0 --gate_lr_mult 10 --gate_wd 0"
( run 0 t24_p00 $SKIP --gate_penalty 0.0 --seed 0 ) &
( run 1 t24_p01 $SKIP --gate_penalty 0.1 --seed 0 ) &
( run 2 t24_fixed $BASE --variant loop_fixed --seed 0 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue14.status"
