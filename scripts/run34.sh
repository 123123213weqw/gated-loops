#!/bin/bash
# The matched-window comparison again, scored on validation text the runs have
# never seen, on four times as much of it.
#
# What is wrong with retrofit8/9: the TinyStories train and valid files were cut
# from one stream, so 8.8% of the scored text lies in a 32-token stretch that is
# also in the training pool, and each run had drawn 1.8-2.3% of the scored tokens
# when it was scored.
#
# The fix is on the training side. Removing the overlapping stories from the
# validation file takes out the typical, easier ones (a scored block with a
# near-duplicate in the pool reads 1.27 at step 250, one without 1.42), so
# what is left stands for a different distribution. Instead
# scripts/decontaminate_pool.py replaces every training block that shares a
# 32-token window with the scored text by its nearest clean neighbour. The pool
# keeps its size, so a seed draws the same block indices in the same order as in
# retrofit8/9 and only the flagged positions hold different text.
#
# The earlier runs also scored only the first 128 blocks, which are the easiest
# part of the validation file: 1.11 at step 250 against 1.46 for the next 384.
#
# Five arms, three seeds each, equal FLOPs to dense (3600 x 24 = 3086 x 28):
#   dense, loop x2 on 2:6, 5:9, 9:13, 17:21
# One seed of every arm per wave, five GPUs. Scored on 512 blocks (262k tokens)
# instead of 128; the first 128 of them are the blocks retrofit8/9 scored.
P=python3
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/retrofit10
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D="--model /data/wangyue/models/SmolLM2-1.7B \
   --train /data/wangyue/datasets/tinystories/train.txt \
   --train_cache /data/wangyue/runs/cache/cache_SmolLM2-1.7B_train_512_decontam.pt \
   --valid /data/wangyue/datasets/tinystories/valid.txt --out $OUT \
   --max_train_blocks 200000 --optim adafactor --amp --grad_ckpt --accum 1 \
   --lr 1e-4 --bs 8 --block 512 --eval_blocks 512 --eval_bs 4 --eval_every 250 \
   --sched cosine --warmup 100 --eval_depths 0"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu $P -u retrofit2.py --tag "$tag" $D "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue34.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue34.status"
for s in 0 1 2; do
  ( run 0 c_dense_s$s  --variant control   --steps 3600 --seed $s ) &
  ( run 1 c_2_6_s$s    --variant mid_fixed --loop_start 2  --loop_end 6  --loops 2 --steps 3086 --seed $s ) &
  ( run 2 c_5_9_s$s    --variant mid_fixed --loop_start 5  --loop_end 9  --loops 2 --steps 3086 --seed $s ) &
  ( run 3 c_9_13_s$s   --variant mid_fixed --loop_start 9  --loop_end 13 --loops 2 --steps 3086 --seed $s ) &
  ( run 7 c_17_21_s$s  --variant mid_fixed --loop_start 17 --loop_end 21 --loops 2 --steps 3086 --seed $s ) &
  wait
  echo "WAVE $s done $(date +%H:%M:%S)" >> "$OUT/queue34.status"
done
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue34.status"
