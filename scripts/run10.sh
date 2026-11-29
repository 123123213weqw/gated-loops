#!/bin/bash
# GLM-5.4-style middle-block loop on SmolLM-135M.
# 30 layers, middle 11:21 repeated twice = 40 passes (+33% compute).
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/retrofit2
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--steps 3000 --eval_every 750 --bs 8 --block 512 --lr 1e-4 --eval_blocks 64"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" -u retrofit2.py --tag "$tag" --out "$OUT" $COMMON "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue.status"
( run 0 r2_control  --variant control ) &
( run 1 r2_fixed    --variant mid_fixed ) &
( run 2 r2_rot      --variant mid_rot --gate_lr_mult 10 ) &
wait
( run 1 r2_gate     --variant mid_gate --gate_lr_mult 10 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue.status"
