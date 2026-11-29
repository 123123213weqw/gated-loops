#!/bin/bash
# Qwen3-1.7B, 3 variants x 2 seeds, 10x corpus, 6000 steps.
# 28 layers, middle 10:20 looped twice = 38 passes (+36%, GLM-5.4 proportion).
# Compute matched: loop 6000x38 = 228k pass-steps, control 8100x28 = 227k.
P=python3
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/qwen3
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA="--model /data/wangyue/models/Qwen_Qwen3-1.7B \
      --train /data/wangyue/datasets/tinystories/train.txt \
      --valid /data/wangyue/datasets/tinystories/valid.txt --out $OUT \
      --max_train_blocks 200000 --optim adafactor --amp --accum 1 \
      --lr 1e-4 --bs 8 --block 512 --eval_blocks 128 --eval_depths 3 \
      --eval_every 1000 --loop_start 10 --loop_end 20 --loops 2"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" -u retrofit2.py --tag "$tag" $DATA "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue.status"
( run 0 q3_control_s0 --variant control --steps 8100 --seed 0 ) &
( run 1 q3_control_s1 --variant control --steps 8100 --seed 1 ) &
( run 2 q3_fixed_s0   --variant mid_fixed --steps 6000 --seed 0 ) &
( run 3 q3_fixed_s1   --variant mid_fixed --steps 6000 --seed 1 ) &
( run 4 q3_gate_s0    --variant mid_gate --gate_lr_mult 10 --steps 6000 --seed 0 ) &
( run 5 q3_gate_s1    --variant mid_gate --gate_lr_mult 10 --steps 6000 --seed 1 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue.status"
