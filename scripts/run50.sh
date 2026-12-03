#!/bin/bash
# Section 13's dense arm, on the loop's schedule.
#
# Section 13 reports the front loop (2:6 run twice) 0.0072 +- 0.0004 nats
# better than the dense model at equal tokens, on three seeds. That comparison
# is made at step 2000 with the loop on a 3086-step cosine and the dense arm on
# a 3600-step one, so at that step the loop runs at 0.375 of its peak rate and
# the dense arm at 0.49, at a peak (1e-4) where the loss sits well above its
# annealed value. Section 16 found a loop's lead of this kind to be its shorter
# schedule: a dense model trained on the loop's own schedule matched it to
# 0.0006 at every step. This repeats the dense arm of retrofit10 with --steps
# 3086 and nothing else changed, so that the loop can be read against a dense
# model with the same number of steps and the same schedule. Eager and with
# gradient checkpointing, as the arms it is compared with were run.
P=python3
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/retrofit11
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D="--model /data/wangyue/models/SmolLM2-1.7B \
   --train /data/wangyue/datasets/tinystories/train.txt \
   --train_cache /data/wangyue/runs/cache/cache_SmolLM2-1.7B_train_512_decontam.pt \
   --valid /data/wangyue/datasets/tinystories/valid.txt --out $OUT \
   --max_train_blocks 200000 --optim adafactor --amp --grad_ckpt --accum 1 \
   --lr 1e-4 --bs 8 --block 512 --eval_blocks 512 --eval_bs 4 --eval_every 250 \
   --sched cosine --warmup 100 --eval_depths 0 --variant control --steps 3086"

run() {
  gpu=$1; s=$2
  CUDA_VISIBLE_DEVICES=$gpu $P -u retrofit2.py --tag cd12_s$s $D --seed $s > "$OUT/cd12_s$s.log" 2>&1
  echo "DONE cd12_s$s $(date +%H:%M:%S)" >> "$OUT/queue50.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue50.status"
# the cards come free as run46, run47 and the loop arm of run47 finish
( until grep -q "ALL DONE" /data/wangyue/runs/mech_l40/queue46.status 2>/dev/null; do sleep 60; done
  run 2 0 ) &
( until grep -q "^DONE k_ctrl_a25 " /data/wangyue/runs/lr_l40/queue47.status 2>/dev/null; do sleep 60; done
  run 3 1 ) &
( until grep -q "ALL DONE" /data/wangyue/runs/lr_l40/queue47.status 2>/dev/null; do sleep 60; done
  run 7 2 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue50.status"
