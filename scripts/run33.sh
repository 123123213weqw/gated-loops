#!/bin/bash
# The front-but-expensive control for the matched-width comparison. 2:6 is front
# and cheap to duplicate (+0.079 before training), 9:13 is middle and cheap
# (+0.086), 17:21 is back and expensive (+0.297). This arm is front and
# expensive: 5:9 contains layer 7, whose ablation costs 3.24 and whose
# duplication costs 0.67 as part of 4:8. If placement matters, 5:9 should do
# well; if the untrained duplication cost matters, it should not.
#
# Same width, seed, steps and schedule as run32: 4 layers, 28 passes, 3086
# steps = 3600 x 24/28, one seed at a time on GPU 1.
P=python3
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/retrofit9
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D="--model /data/wangyue/models/SmolLM2-1.7B \
   --train /data/wangyue/datasets/tinystories/train.txt \
   --valid /data/wangyue/datasets/tinystories/valid.txt --out $OUT \
   --max_train_blocks 200000 --optim adafactor --amp --grad_ckpt --accum 1 \
   --lr 1e-4 --bs 8 --block 512 --eval_blocks 128 --eval_bs 4 --eval_every 250 \
   --sched cosine --warmup 100 --eval_depths 0 --variant mid_fixed --loops 2 \
   --steps 3086 --loop_start 5 --loop_end 9"

for s in 0 1 2; do
  CUDA_VISIBLE_DEVICES=1 $P -u retrofit2.py --tag w5_9_s$s $D --seed $s \
    > "$OUT/w5_9_s$s.log" 2>&1
  echo "DONE w5_9_s$s $(date +%H:%M:%S)" >> "$OUT/queue33.status"
done
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue33.status"
