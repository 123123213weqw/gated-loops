#!/bin/bash
# Round 5: hard (straight-through) gates. No step embedding -- round 4 showed
# it breaks the iteration-invariant structure. Gate starts open (b=+3) so the
# model begins as the fixed-step baseline and the compute price decides skips.
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/loopgate
COMMON="--steps 7000 --eval_every 500 --bs 256 --tasks copy,ptr --aux_mode last \
        --hops_schedule --L_ge_hops --d 256 --ffn 1024 --heads 8"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" -u loopgate.py --tag "$tag" --out "$OUT" $COMMON "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue5.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue5.status"
( run 0 r5_fixed --variant loop_fixed --seed 0 ) &
( run 1 r5_hard_pen --variant loop_gated --hard_gate --b_init 3 --gate_lr_mult 10 --gate_penalty 0.02 --seed 0 ) &
( run 2 r5_hard_nopen --variant loop_gated --hard_gate --b_init 3 --gate_lr_mult 10 --seed 0 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue5.status"
