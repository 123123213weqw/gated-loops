#!/bin/bash
# Parallel sweep on the code corpus: seeds for dense/shared, the unshared
# variant, and a rerun of shared that also evaluates at its trained depth.
P=python3
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/code
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D="--model /data/wangyue/models/Qwen_Qwen3-1.7B \
   --train /data/wangyue/datasets/code/synth_train.py \
   --valid /data/wangyue/datasets/code/synth_valid.py --out $OUT \
   --max_train_blocks 2000 --optim adamw --amp --grad_ckpt --accum 8 \
   --lr 1e-4 --bs 1 --block 512 --eval_blocks 32 --eval_every 250 \
  "

CUDA_VISIBLE_DEVICES=0 $P -u retrofit2.py --tag c_dense_s1 --save_final $OUT/c_dense_s1.pt --variant control \
  --steps 1000 --eval_depths 1 --seed 1 $D > "$OUT/c_dense_s1.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 $P -u retrofit2.py --tag c_shared_s1 --save_final $OUT/c_shared_s1.pt --variant mid_fixed \
  --steps 737 --loop_start 10 --loop_end 20 --loops 2 --eval_depths 2 --seed 1 \
  $D > "$OUT/c_shared_s1.log" 2>&1 &
CUDA_VISIBLE_DEVICES=3 $P -u retrofit2.py --tag c_unshared_s0 --save_final $OUT/c_unshared_s0.pt --variant mid_fixed \
  --unshare --steps 737 --loop_start 10 --loop_end 20 --loops 2 --eval_depths 2 \
  --seed 0 $D > "$OUT/c_unshared_s0.log" 2>&1 &
CUDA_VISIBLE_DEVICES=7 $P -u retrofit2.py --tag c_shared_s0b --save_final $OUT/c_shared_s0b.pt --variant mid_fixed \
  --steps 737 --loop_start 10 --loop_end 20 --loops 2 --eval_depths 2 --seed 0 \
  $D > "$OUT/c_shared_s0b.log" 2>&1 &
wait
echo "DONE $(date +%H:%M:%S)" >> "$OUT/queue2.status"
