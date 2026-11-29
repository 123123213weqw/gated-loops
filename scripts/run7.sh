#!/bin/bash
# Seed replication of the synthetic hop3 result: r3_fixed learned 3-hop,
# r5_fixed (same setup, different schedule) did not. Is it a coin flip?
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/loopgate
COMMON="--steps 6000 --eval_every 500 --bs 256 --tasks copy,ptr --aux_mode last \
        --hops_schedule --L_ge_hops --d 256 --ffn 1024 --heads 8"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" -u loopgate.py --tag "$tag" --out "$OUT" $COMMON "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue7.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue7.status"
( run 0 s1_fixed --variant loop_fixed --seed 1 ) &
( run 1 s2_fixed --variant loop_fixed --seed 2 ) &
( run 2 s3_fixed --variant loop_fixed --seed 3 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue7.status"
