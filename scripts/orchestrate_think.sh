#!/bin/bash
# Local orchestration between the two machines (they cannot reach each other):
# wait for the traces on Star, relay them through this Mac to the L40 host, then
# start the fine-tuning queue there.
set -e
L="$(cd "$(dirname "$0")/.." && pwd)"

until ssh -o ConnectTimeout=12 Star_4090D_TS \
    'grep -q "TRACES DONE" /data/wangyue/runs/gsm8k_traces/queue.status' 2>/dev/null; do
  sleep 60
done
mkdir -p "$L/results/gsm8k2"
rsync -az Star_4090D_TS:/data/wangyue/runs/gsm8k_traces/traces.jsonl \
    "$L/results/gsm8k2/traces.jsonl"
rsync -az "$L/results/gsm8k2/traces.jsonl" \
    WZU_L40_Jump:/data/wangyue/runs/gsm8k2/traces.jsonl
rsync -az "$L/sft_think.py" "$L/scripts/run28.sh" WZU_L40_Jump:/data/wangyue/code/loopgate/
ssh -o ConnectTimeout=12 WZU_L40_Jump \
    'cd /data/wangyue/code/loopgate && nohup setsid bash run28.sh >/dev/null 2>&1 </dev/null &'
echo "relayed $(wc -l < "$L/results/gsm8k2/traces.jsonl") traces and started run28 on the L40 host"
