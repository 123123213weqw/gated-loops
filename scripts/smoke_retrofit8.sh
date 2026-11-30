#!/bin/bash
# Six-step smoke test of every variant used in the verification runs.
# Usage: CUDA_VISIBLE_DEVICES=0 bash scripts/smoke_retrofit8.sh
P=python3
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/retrofit8
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=${CUDA_VISIBLE_DEVICES:-0}
D="--model /data/wangyue/models/SmolLM2-1.7B \
   --train /data/wangyue/datasets/tinystories/train.txt \
   --valid /data/wangyue/datasets/tinystories/valid.txt --out $OUT \
   --max_train_blocks 200000 --optim adafactor --amp --grad_ckpt --accum 1 \
   --lr 1e-4 --bs 8 --block 512 --eval_blocks 128 --eval_bs 4 --eval_every 3 \
   --steps 6 --sched cosine --warmup 2 --eval_depths 0 --seed 0"

run() {
  tag=$1; shift
  echo "== $tag"
  CUDA_VISIBLE_DEVICES=$G timeout 900 $P -u retrofit2.py --tag "$tag" $D "$@" \
    > "$OUT/$tag.log" 2>&1
  grep -E "^\[|^  step|Error|Traceback|OutOfMemory" "$OUT/$tag.log" | tail -3
  grep -c '"blocks"' "$OUT/$tag.jsonl" 2>/dev/null | sed 's/^/   eval records with per-block losses: /'
}

run sm_dense --variant control
run sm_loop2 --variant mid_fixed --loop_start 9 --loop_end 17 --loops 2
run sm_loop4 --variant mid_fixed --loop_start 7 --loop_end 13 --loops 4
run sm_unsh  --variant mid_fixed --unshare --loop_start 9 --loop_end 17 --loops 2
rm -f "$OUT"/sm_*.jsonl
