#!/bin/bash
# Score every exported from-scratch checkpoint on the extra problem sets: GSM-Symbolic
# (main, p1, p2), GSM1k and MATH. One card, one model at a time; skips a model that has
# been scored, so it can be run again when more checkpoints exist.
#
#   scripts/eval_more.sh CARD
#   CKPT_DIR=/data/wangyue/runs/math_scratch/ckpt360 scripts/eval_more.sh CARD   for the 360M arm
cd "$(dirname "$0")/.." || exit 1
M=${MATH_SCRATCH:-/data/wangyue/runs/math_scratch}
CK=${CKPT_DIR:-$M/ckpt}
for V in /data1/wangyue/hy4-flash-l40/venv/bin/python /data/wangyue/venvs/vllm/bin/python; do
  [ -x $V ] && break
done
FR=0.12            # the L40 cards have a training run on them as well
[ -x /data1/wangyue/hy4-flash-l40/venv/bin/python ] || FR=0.3
ls $CK | sort | while read tag; do
  [ -f $CK/$tag/config.json ] || continue
  [ -f $M/eval/$tag.gsm1k.score.json ] && continue
  echo "MORE START $tag $(date +%H:%M:%S)" >> $M/queue.status
  CUDA_VISIBLE_DEVICES=$1 $V -W ignore scratch_eval.py --model $CK/$tag --problems $M \
      --files gsmsym.jsonl,gsmsym_p1.jsonl,gsmsym_p2.jsonl,gsm1k.jsonl,math.jsonl \
      --out $M/eval --gpu_frac $FR >> $M/eval_more.log 2>&1 \
    && echo "MORE $tag $(grep '^{' $M/eval_more.log | tail -5 | cut -c1-110 | tr '\n' ' ')" >> $M/queue.status \
    || echo "MORE FAILED $tag" >> $M/queue.status
done
echo "MORE ALL DONE $(date +%H:%M:%S)" >> $M/queue.status
