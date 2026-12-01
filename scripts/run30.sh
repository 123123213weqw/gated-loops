#!/bin/bash
# Thinking-regime comparison at full budget. Dense and looped Qwen3-1.7B are
# fine-tuned with AdamW (lr 1e-5, chosen on held-out trace loss) on the same
# 2679 self-generated traces, two seeds per arm, equal FLOPs
# (400 x 28 = 295 x 38 passes). Scored on 200 GSM8K test problems, greedy,
# 3072-token budget. Waits for the diagnostics to release the GPUs.
P=python3
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/gsm8k2
T=$O/traces.jsonl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

until grep -q "ALL DONE" "$O/queue_diag.status" 2>/dev/null; do sleep 30; done
rm -f "$O/think_sft.jsonl" "$O/queue30.status"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu $P -u sft_think.py --tag "$tag" --traces "$T" \
    --out "$O/think_sft.jsonl" "$@" > "$O/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$O/queue30.status"
}

echo "START $(date +%H:%M:%S)" >> "$O/queue30.status"
( run 0 tr_dense_s0 --variant dense --lr 1e-5 --steps 400 --gen_bs 24 --seed 0 ) &
( run 1 tr_loop_s0  --variant loop  --lr 1e-5 --steps 295 --gen_bs 16 --seed 0 ) &
( run 2 tr_dense_s1 --variant dense --lr 1e-5 --steps 400 --gen_bs 24 --seed 1 ) &
( run 7 tr_loop_s1  --variant loop  --lr 1e-5 --steps 295 --gen_bs 16 --seed 1 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$O/queue30.status"
