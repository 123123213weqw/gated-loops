#!/bin/bash
# Round 4: (a) does a step-index embedding unlock hop generalisation past L=4?
#          (b) does pricing the gate break the gate/block scale gauge?
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/loopgate
COMMON="--steps 8000 --eval_every 500 --bs 256 --tasks copy,ptr --aux_mode last \
        --hops_schedule --L_ge_hops --d 256 --ffn 1024 --heads 8"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" -u loopgate.py --tag "$tag" --out "$OUT" $COMMON "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue4.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue4.status"
( run 0 r4_fixed_sine --variant loop_fixed --step_emb sine --seed 0 ) &
( run 1 r4_gate_pen   --variant loop_gated --step_emb sine --gate_step --gate_penalty 0.05 --b_init -2 --seed 0 ) &
( run 2 r4_gate_nopen --variant loop_gated --step_emb sine --gate_step --b_init -2 --seed 0 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue4.status"
