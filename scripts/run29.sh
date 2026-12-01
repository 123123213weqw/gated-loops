#!/bin/bash
# Four short diagnostics before the real fine-tune: is AdamW well behaved on the
# model's own traces, at lr 1e-5 and 2e-5, for the dense and the looped stack?
# 60 steps each, held-out loss every 20 steps, then 100 GSM8K test problems.
P=python3
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/gsm8k2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rm -f "$O/diag.jsonl"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu $P -u sft_think.py --tag "$tag" --optim adamw \
    --steps 60 --val_every 20 --limit 100 --out "$O/diag.jsonl" "$@" \
    > "$O/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$O/queue_diag.status"
}

echo "START $(date +%H:%M:%S)" > "$O/queue_diag.status"
( run 0 dg_dense_lr2e5 --variant dense --lr 2e-5 --gen_bs 24 ) &
( run 1 dg_loop_lr1e5  --variant loop  --lr 1e-5 --gen_bs 16 ) &
( run 7 dg_loop_lr2e5  --variant loop  --lr 2e-5 --gen_bs 16 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$O/queue_diag.status"
