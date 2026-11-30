#!/bin/bash
# Synthetic re-verification.
#   v_fixed_s{0,1,2}  4 shared layers x 6 passes (seed 0 is the existing t24_fixed)
#   v_plain24_s*      24 distinct layers, the equal-compute unlooped stack
#   v_plain16_s*      16 distinct layers
# Same curriculum, steps and budget for every run.
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/loopgate
COMMON="--rope --hops_schedule --hops_max_train 4 --aux_mode last --tasks copy,ptr \
        --d 256 --ffn 1024 --heads 8 --steps 24000 --eval_every 2000 --bs 256"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" -u loopgate.py --tag "$tag" --out "$OUT" $COMMON "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue_v.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue_v.status"
( run 0 v_fixed_s1   --variant loop_fixed --layers 4 --fixed_L 6     --seed 1
  run 0 v_plain16_s0 --variant plain --layers 4 --train_loops 4      --seed 0 ) &
( run 1 v_fixed_s2   --variant loop_fixed --layers 4 --fixed_L 6     --seed 2
  run 1 v_plain16_s1 --variant plain --layers 4 --train_loops 4      --seed 1 ) &
( run 2 v_plain24_s0 --variant plain --layers 4 --train_loops 6      --seed 0
  run 2 v_plain24_s1 --variant plain --layers 4 --train_loops 6      --seed 1 ) &
wait
( run 0 v_plain24_s2 --variant plain --layers 4 --train_loops 6      --seed 2 ) &
( run 1 v_plain16_s2 --variant plain --layers 4 --train_loops 4      --seed 2 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue_v.status"
