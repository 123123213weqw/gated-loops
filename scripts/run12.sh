#!/bin/bash
# Does more capacity close the gap? Scale sweep on the same 3-hop task.
# The question is not "does accuracy go up" but "at which L does 3-hop become
# learnable": if it is learnable at L=1 the loop is useless, if only at L>=3 the
# loop is doing real work.
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/loopgate
BASE="--steps 12000 --eval_every 2000 --bs 256 --tasks copy,ptr --aux_mode last \
      --hops_schedule --L_ge_hops --heads 8 --rope --hops_max_train 3 \
      --variant loop_fixed"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" -u loopgate.py --tag "$tag" --out "$OUT" "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue12.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue12.status"
( run 0 s256 $BASE --d 256 --ffn 1024 --seed 0 ) &
( run 1 s384 $BASE --d 384 --ffn 1536 --seed 0 ) &
( run 2 s512 $BASE --d 512 --ffn 2048 --seed 0 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue12.status"
