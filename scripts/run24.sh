#!/bin/bash
# Retrofit re-verification: SmolLM2-1.7B on TinyStories, three seeds per arm,
# equal FLOPs per arm (about 86.5k pass-steps), warmup + cosine schedule, and
# per-block validation losses so runs can be compared with a paired bootstrap.
#
#   dense : 24 passes, 3600 steps
#   loop2 : layers 9:17 twice, 32 passes, 2700 steps
#   loop4 : layers 7:13 four times, 42 passes, 2062 steps   (does a stronger loop help?)
#   unsh2 : loop2 with deep-copied layers, 2700 steps        (cost of sharing)
#
# Every arm logs at steps 250, 500, ..., 2000 as well, which gives an
# equal-token comparison on top of the equal-FLOPs one at the end.
P=python3
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/retrofit8
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D="--model /data/wangyue/models/SmolLM2-1.7B \
   --train /data/wangyue/datasets/tinystories/train.txt \
   --valid /data/wangyue/datasets/tinystories/valid.txt --out $OUT \
   --max_train_blocks 200000 --optim adafactor --amp --grad_ckpt --accum 1 \
   --lr 1e-4 --bs 8 --block 512 --eval_blocks 128 --eval_bs 4 --eval_every 250 \
   --sched cosine --warmup 100 --eval_depths 0"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" -u retrofit2.py --tag "$tag" $D "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue.status"
for s in 0 1 2; do
  ( run 0 r8_dense_s$s --variant control   --steps 3600 --seed $s ) &
  ( run 1 r8_loop2_s$s --variant mid_fixed --loop_start 9 --loop_end 17 --loops 2 \
        --steps 2700 --seed $s ) &
  ( run 7 r8_loop4_s$s --variant mid_fixed --loop_start 7 --loop_end 13 --loops 4 \
        --steps 2062 --seed $s ) &
  ( run 2 r8_unsh2_s$s --variant mid_fixed --unshare --loop_start 9 --loop_end 17 \
        --loops 2 --steps 2700 --seed $s ) &
  wait
  echo "ROUND $s done $(date +%H:%M:%S)" >> "$OUT/queue.status"
done
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue.status"
