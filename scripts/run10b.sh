#!/bin/bash
# Compute-matched control: the looped runs do 40 passes vs 30, i.e. +33%.
# 3000 steps * 40/30 = 4000 steps of the plain model costs the same.
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/retrofit2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

until grep -q "ALL DONE" "$OUT/queue.status" 2>/dev/null; do sleep 20; done

CUDA_VISIBLE_DEVICES=0 "$P" -u retrofit2.py --tag r2_control_4k --out "$OUT" --variant control \
  --steps 4000 --eval_every 1000 --bs 8 --block 512 --lr 1e-4 --eval_blocks 64 \
  > "$OUT/r2_control_4k.log" 2>&1
echo "DONE r2_control_4k $(date +%H:%M:%S)" >> "$OUT/queue.status"
echo "ALL DONE 4k $(date +%H:%M:%S)" >> "$OUT/queue2.status"
