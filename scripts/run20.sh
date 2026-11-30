#!/bin/bash
# Seed 1 of the 10x TinyStories retrofit (seed 0 already finished).
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/retrofit5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D="--model /data/wangyue/models/SmolLM2-1.7B \
   --train /data/wangyue/datasets/tinystories/train.txt \
   --valid /data/wangyue/datasets/tinystories/valid.txt --out $OUT \
   --max_train_blocks 200000 --optim adafactor --amp --grad_ckpt --accum 4 \
   --lr 1e-4 --bs 2 --block 512 --eval_blocks 128 --eval_depths 3 \
   --eval_every 1000 --loop_start 8 --loop_end 16 --loops 2 --seed 1"

CUDA_VISIBLE_DEVICES=0 "$P" -u retrofit2.py --tag b2_s1_control_10x --variant control \
  --steps 4000 $D > "$OUT/b2_s1_control_10x.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 "$P" -u retrofit2.py --tag b2_s1_fixed_10x --variant mid_fixed \
  --steps 3000 $D > "$OUT/b2_s1_fixed_10x.log" 2>&1 &
CUDA_VISIBLE_DEVICES=2 "$P" -u retrofit2.py --tag b2_s1_gate_10x --variant mid_gate \
  --gate_lr_mult 10 --steps 3000 $D > "$OUT/b2_s1_gate_10x.log" 2>&1 &
wait
echo "DONE seed1 $(date +%H:%M:%S)" >> "$OUT/queue_seed1.status"
