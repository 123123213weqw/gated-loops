#!/bin/bash
# Thinking regime with the loop where it does the least harm untrained: Qwen3
# layers 2:6 repeated twice (36 passes, +29%).
#   equal FLOPs to the dense arm (400 x 28): 350 steps x 32, two seeds
#   equal steps to the dense arm:             400 steps,       two seeds
P=python3
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/gsm8k2
T=$O/traces.jsonl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rm -f "$O/queue31.status"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu $P -u sft_think.py --tag "$tag" --traces "$T" \
    --out "$O/think_sft.jsonl" --variant loop --lo 2 --hi 6 --loops 2 \
    --lr 1e-5 --gen_bs 16 "$@" > "$O/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$O/queue31.status"
}

echo "START $(date +%H:%M:%S)" >> "$O/queue31.status"
( run 1 tf_loop350_s0 --steps 350 --seed 0 ) &
( run 2 tf_loop350_s1 --steps 350 --seed 1 ) &
( run 7 tf_loop400_s0 --steps 400 --seed 0 ) &
wait
( run 1 tf_loop400_s1 --steps 400 --seed 1 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$O/queue31.status"
