#!/bin/bash
# GSM8K queue: dense (already running) -> loop -> gate -> depth sweep.
# All at matched FLOPs: dense 1000 x 28 = loop/gate 737 x 38.
P=python3
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/gsm8k

until ! pgrep -f "tag dense_s0" > /dev/null; do sleep 60; done
echo "dense done $(date +%H:%M:%S)" >> "$OUT/queue.status"

CUDA_VISIBLE_DEVICES=7 $P -u gsm8k.py --variant loop --steps 737 --bs 4 --max_len 640 \
  --limit 200 --max_new_tokens 384 --eval_depths 2 --tag loop_s0 \
  > "$OUT/loop_s0.log" 2>&1
echo "loop done $(date +%H:%M:%S)" >> "$OUT/queue.status"

CUDA_VISIBLE_DEVICES=7 $P -u gsm8k.py --variant gate --steps 737 --bs 4 --max_len 640 \
  --limit 200 --max_new_tokens 384 --eval_depths 2 --tag gate_s0 \
  > "$OUT/gate_s0.log" 2>&1
echo "gate done $(date +%H:%M:%S)" >> "$OUT/queue.status"

# elastic depth: does a looped model survive other depths?
for d in 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=7 $P -u gsm8k.py --eval_only --variant loop --limit 60 \
    --max_new_tokens 384 --eval_depths $d --tag loop_s0 \
    > "$OUT/loop_s0_depth$d.log" 2>&1
  echo "depth $d done $(date +%H:%M:%S)" >> "$OUT/queue.status"
done
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue.status"
