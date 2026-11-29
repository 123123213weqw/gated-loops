#!/bin/bash
# GLM-5.4-style middle-block loop, trained long enough to get past the phase
# change, on a corpus the model was not pretrained on (TinyStories).
#
# Compute-matched: looped runs do 40 passes/step, control does 30, so the
# control gets 4/3 as many steps for the same FLOPs.
#
#   loop: 3000 steps x 40 = 120k pass-steps
#   ctrl: 4000 steps x 30 = 120k pass-steps
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/retrofit3
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA="--model /data/wangyue/models/SmolLM-135M \
      --train /data/wangyue/datasets/tinystories/train.txt \
      --valid /data/wangyue/datasets/tinystories/valid.txt --out $OUT \
      --bs 8 --block 512 --lr 1e-4 --eval_blocks 256 --eval_depths 3 \
      --eval_every 500"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" -u retrofit2.py --tag "$tag" $DATA "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue.status"
( run 0 ts_control_4k --variant control --steps 4000 ) &
( run 1 ts_fixed_3k   --variant mid_fixed --steps 3000 ) &
( run 2 ts_gate_3k    --variant mid_gate --gate_lr_mult 10 --steps 3000 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue.status"
