#!/bin/bash
# 1.7B validation: does the middle-block loop pay at a size where the model
# has something worth computing twice?
#
# SmolLM2-1.7B, 24 layers, middle 8:16 looped twice -> 32 passes (+33%).
# Compute-matched against the control (24 passes):
#   loop 3000 x 32 = 96k   |   control 4000 x 24 = 96k
#
# fp32 master weights + bf16 autocast + gradient checkpointing + Adafactor,
# which is what fits on a 24GB card at batch 4 (accumulated to 8).
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/retrofit4
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA="--model /data/wangyue/models/SmolLM2-1.7B \
      --train /data/wangyue/datasets/tinystories/train.txt \
      --valid /data/wangyue/datasets/tinystories/valid.txt --out $OUT \
      --optim adafactor --amp --grad_ckpt --accum 4 --lr 1e-4 \
      --bs 2 --block 512 --eval_blocks 128 --eval_depths 3 --eval_every 1000 \
      --loop_start 8 --loop_end 16 --loops 2"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" -u retrofit2.py --tag "$tag" $DATA "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue.status"
( run 0 b1_control_4k --variant control --steps 4000 ) &
( run 1 b1_fixed_3k   --variant mid_fixed --steps 3000 ) &
( run 2 b1_gate_3k    --variant mid_gate --gate_lr_mult 10 --steps 3000 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue.status"
