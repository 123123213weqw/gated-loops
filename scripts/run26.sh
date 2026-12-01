#!/bin/bash
# Thinking-regime baselines with no training: the pretrained model, and the same
# model with its middle block repeated twice at inference time. 200 GSM8K test
# problems, greedy, 3072-token budget.
P=python3
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/gsm8k2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}

$P -u sft_think.py --variant dense --zero_shot --limit "${LIMIT:-200}" \
  --gen_bs 32 --tag t_zs_dense > "$O/t_zs_dense.log" 2>&1
$P -u sft_think.py --variant loop --zero_shot --limit "${LIMIT:-200}" \
  --gen_bs 24 --tag t_zs_loop > "$O/t_zs_loop.log" 2>&1
echo "ZS DONE $(date +%H:%M:%S)" >> "$O/queue.status"
