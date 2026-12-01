#!/bin/bash
# Thinking traces for GSM8K with vLLM. The vLLM environment on this machine
# works (the one on the L40 host has a broken transformers).
#   N=4000 CUDA_VISIBLE_DEVICES=1 bash run27.sh
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/gsm8k_traces
M=/data/wangyue/models/loopgate_qwen3-1.7b
N=${N:-4000}
mkdir -p "$O"

$P -u gen_traces_vllm.py render --n "$N" --model "$M" \
  --data /data/wangyue/datasets/gsm8k/train.parquet --out "$O" > "$O/render.log" 2>&1
echo "rendered $(date +%H:%M:%S)" >> "$O/queue.status"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1} \
  $P -u gen_traces_vllm.py gen --model "$M" --out "$O" > "$O/gen.log" 2>&1
echo "generated $(date +%H:%M:%S)" >> "$O/queue.status"
$P -u gen_traces_vllm.py filter --model "$M" --out "$O" > "$O/filter.log" 2>&1
cat "$O/filter.log" >> "$O/queue.status"
echo "TRACES DONE $(date +%H:%M:%S)" >> "$O/queue.status"
