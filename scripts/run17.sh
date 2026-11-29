#!/bin/bash
# 10x corpus: same steps, same compute matching, but the block pool grows
# 10x (20k -> 200k blocks), so repetition drops from 1.2 passes over the
# corpus to 0.12. Tests whether the loop only lost because it memorised.
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/retrofit5
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA="--model /data/wangyue/models/SmolLM2-1.7B \
      --train /data/wangyue/datasets/tinystories/train.txt \
      --valid /data/wangyue/datasets/tinystories/valid.txt --out $OUT \
      --max_train_blocks 200000 \
      --optim adafactor --amp --grad_ckpt --accum 4 --lr 1e-4 \
      --bs 2 --block 512 --eval_blocks 128 --eval_depths 3 --eval_every 1000 \
      --loop_start 8 --loop_end 16 --loops 2"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" -u retrofit2.py --tag "$tag" $DATA "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue.status"
}

# the fixed run gets the idle GPU now; the other two wait for the current queue
CUDA_VISIBLE_DEVICES=1 "$P" -u retrofit2.py --tag b2_fixed_10x --variant mid_fixed \
  --steps 3000 $DATA > "$OUT/b2_fixed_10x.log" 2>&1
echo "DONE b2_fixed_10x $(date +%H:%M:%S)" >> "$OUT/queue.status"

until grep -q "ALL DONE" /data/wangyue/runs/retrofit4/queue.status 2>/dev/null; do sleep 30; done

echo "START2 $(date +%H:%M:%S)" >> "$OUT/queue.status"
( run 0 b2_control_10x --variant control --steps 4000 ) &
( run 2 b2_gate_10x --variant mid_gate --gate_lr_mult 10 --steps 3000 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue.status"
