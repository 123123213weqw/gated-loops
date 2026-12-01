#!/bin/bash
# Thinking-regime comparison. Dense vs looped Qwen3-1.7B, both fine-tuned on the
# model's own correct GSM8K traces, at equal FLOPs (300 x 28 = 221 x 38 passes),
# two learning rates per arm. Waits for the traces and for the GPUs that
# run24.sh is using.
P=python3
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/gsm8k2
T=$O/traces.jsonl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

until [ -s "$T" ] && grep -q "ALL DONE" /data/wangyue/runs/retrofit8/queue.status 2>/dev/null; do
  sleep 60
done
echo "START $(date +%H:%M:%S)" >> "$O/queue28.status"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu $P -u sft_think.py --tag "$tag" --traces "$T" \
    --out "$O/think_sft.jsonl" "$@" > "$O/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$O/queue28.status"
}

( run 0 ts_dense_lr3e5 --variant dense --lr 3e-5 --steps 300 --gen_bs 24 ) &
( run 1 ts_loop_lr3e5  --variant loop  --lr 3e-5 --steps 221 --gen_bs 16 ) &
( run 2 ts_dense_lr1e4 --variant dense --lr 1e-4 --steps 300 --gen_bs 24 ) &
( run 7 ts_loop_lr1e4  --variant loop  --lr 1e-4 --steps 221 --gen_bs 16 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$O/queue28.status"
