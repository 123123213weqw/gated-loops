#!/bin/bash
# The matched-window comparison again, scored on a validation file with no
# overlap with the training file. Training is unchanged (same corpus, same
# seed, same steps), so the models should match the retrofit9 arms; only the
# scored text changes, from one where 8.8% of tokens sit in a 32-token stretch
# that is also in the training pool to one where none do.
#
# Five arms, three seeds each, equal FLOPs to dense (3600 x 24 = 3086 x 28):
#   dense, loop x2 on 2:6, 5:9, 9:13, 17:21
# One seed of every arm per wave, five GPUs.
#
# Scored on 512 blocks (262k tokens) instead of 128, which halves the width of
# a paired interval; the first eval is slower but training is the same.
P=python3
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/retrofit10
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D="--model /data/wangyue/models/SmolLM2-1.7B \
   --train /data/wangyue/datasets/tinystories/train.txt \
   --valid /data/wangyue/datasets/tinystories/valid_clean.txt --out $OUT \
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
