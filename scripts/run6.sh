#!/bin/bash
# Retrofit SmolLM-135M: loop the existing 30-layer stack, keep training.
# block=512 keeps activation memory bounded: L=2 means 60 layer passes and the
# attention scores dominate. 2x steps keeps the token budget equal to block=1024.
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/retrofit
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--steps 2400 --eval_every 600 --bs 8 --block 512 --lr 1e-4 --eval_blocks 64"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" -u retrofit.py --tag "$tag" --out "$OUT" $COMMON "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue.status"
( run 0 rt_control   --variant control ) &
( run 1 rt_fixed     --variant loop_fixed --loops 2 ) &
( run 2 rt_damped    --variant loop_damped --loops 2 --damp 0.5 ) &
wait
( run 1 rt_gate      --variant loop_gate --loops 2 --g0 0.5 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue.status"
