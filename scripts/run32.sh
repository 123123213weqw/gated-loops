#!/bin/bash
# Matched window size. The front-window result (section 13) compared 2:6, a
# 4-layer window, with 9:17, an 8-layer one, so position and width were
# confounded: the front arm paid +14% compute and the middle arm +33%.
# Here the same 4-layer loop sits at three depths, all at equal FLOPs to the
# dense arm (3086 steps = 3600 x 24/28), three seeds each:
#
#   2:6   front   (already run as r8_win25, same config)
#   9:13  middle
#   17:21 back
#
# If the front advantage survives at matched width, it is about position. If
# 9:13 ties 2:6 and both beat 17:21, it is about the untrained duplication cost.
P=python3
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/retrofit9
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D="--model /data/wangyue/models/SmolLM2-1.7B \
   --train /data/wangyue/datasets/tinystories/train.txt \
   --valid /data/wangyue/datasets/tinystories/valid.txt --out $OUT \
   --max_train_blocks 200000 --optim adafactor --amp --grad_ckpt --accum 1 \
   --lr 1e-4 --bs 8 --block 512 --eval_blocks 128 --eval_bs 4 --eval_every 250 \
   --sched cosine --warmup 100 --eval_depths 0 --variant mid_fixed --loops 2 \
   --steps 3086"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu $P -u retrofit2.py --tag "$tag" $D "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue.status"
( run 0 w9_13_s0  --loop_start 9  --loop_end 13 --seed 0 ) &
( run 2 w9_13_s1  --loop_start 9  --loop_end 13 --seed 1 ) &
( run 3 w17_21_s0 --loop_start 17 --loop_end 21 --seed 0 ) &
wait
echo "WAVE1 done $(date +%H:%M:%S)" >> "$OUT/queue.status"
( run 0 w9_13_s2  --loop_start 9  --loop_end 13 --seed 2 ) &
( run 2 w17_21_s1 --loop_start 17 --loop_end 21 --seed 1 ) &
( run 3 w17_21_s2 --loop_start 17 --loop_end 21 --seed 2 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue.status"
