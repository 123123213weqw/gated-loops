#!/bin/bash
# 3-GPU job queue for the gated-loop testbed.
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/loopgate
mkdir -p "$OUT"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" loopgate.py --out "$OUT" \
    --tag "$tag" --steps 15000 --eval_every 500 --bs 256 "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue.status"

( run 0 g_gate_b-2_s0 --variant loop_gated --b_init -2 --seed 0
  run 0 g_gate_b0_s0  --variant loop_gated --b_init  0 --seed 0
  run 0 g_gate_b-2_s1 --variant loop_gated --b_init -2 --seed 1 ) &
( run 1 g_gate_b-6_s0 --variant loop_gated --b_init -6 --seed 0
  run 1 g_fixed_s0    --variant loop_fixed --seed 0
  run 1 g_fixed_s1    --variant loop_fixed --seed 1 ) &
( run 2 g_plain_s0    --variant plain --seed 0
  run 2 g_plain_s1    --variant plain --seed 1
  run 2 g_gate_b-2_s2 --variant loop_gated --b_init -2 --seed 2 ) &

wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue.status"
