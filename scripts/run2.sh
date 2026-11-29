#!/bin/bash
# Round 2: drop modsum, supervise only the final exit, keep copy for the
# "does the gate close on easy inputs" test.
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/loopgate

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" -u loopgate.py --out "$OUT" \
    --tag "$tag" --steps 15000 --eval_every 500 --bs 256 \
    --tasks copy,ptr --aux_mode last "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue2.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue2.status"

( run 0 r2_gate_b-2_s0 --variant loop_gated --b_init -2 --seed 0
  run 0 r2_gate_b-2_s1 --variant loop_gated --b_init -2 --seed 1 ) &
( run 1 r2_gate_b-6_s0 --variant loop_gated --b_init -6 --seed 0
  run 1 r2_fixed_s0    --variant loop_fixed --seed 0 ) &
( run 2 r2_plain_s0    --variant plain --seed 0
  run 2 r2_gate_b0_s0  --variant loop_gated --b_init 0 --seed 0 ) &

wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue2.status"
