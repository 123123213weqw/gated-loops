#!/bin/bash
# Score every exported from-scratch checkpoint on the problem sets it did not train on
# (scripts/ood_problems.py), one card, one model at a time. Skips a model that already
# has a score, so it can be run again when more checkpoints have been exported.
#
#   scripts/eval_ood.sh CARD        on the training host, in its code directory
#
# Each model takes about three minutes for the three sets on an L40 that is also
# training. The vLLM python is the first one found of the two training hosts'.
cd "$(dirname "$0")/.." || exit 1
M=${MATH_SCRATCH:-/data/wangyue/runs/math_scratch}
CK=${CKPT_DIR:-$M/ckpt}
for V in /data1/wangyue/hy4-flash-l40/venv/bin/python /data/wangyue/venvs/vllm/bin/python; do
  [ -x $V ] && break
done
FR=0.25            # the 24GB cards have a training run of 9-11GB on them as well
[ -x /data1/wangyue/hy4-flash-l40/venv/bin/python ] || FR=0.3
ls $CK | sort | while read tag; do
  [ -f $CK/$tag/config.json ] || continue
  [ -f $M/eval/$tag.gsmplus.score.json ] && continue
  echo "OOD START $tag $(date +%H:%M:%S)" >> $M/queue.status
  CUDA_VISIBLE_DEVICES=$1 $V -W ignore scratch_eval.py --model $CK/$tag --problems $M \
      --files gsmplus.jsonl,svamp.jsonl,asdiv.jsonl --out $M/eval --gpu_frac $FR >> $M/eval_ood.log 2>&1 \
    && echo "OOD $tag $(grep '^{' $M/eval_ood.log | tail -3 | cut -c1-120 | tr '\n' ' ')" >> $M/queue.status \
    || echo "OOD FAILED $tag" >> $M/queue.status
done
echo "OOD ALL DONE $(date +%H:%M:%S)" >> $M/queue.status
