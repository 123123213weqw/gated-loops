#!/bin/bash
# Depth encoding under RoPE, easier multi-hop (hops<=2) so the baseline is
# reliable. Tests the user's idea: adaptive depth as a learned rotation angle,
# with its own (higher) learning rate, vs additive step embedding and none.
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
OUT=/data/wangyue/runs/loopgate

# wait for the previous queue to release the GPUs
until grep -q "ALL DONE" "$OUT/queue8.status" 2>/dev/null; do sleep 10; done

COMMON="--steps 12000 --eval_every 1000 --bs 256 --tasks copy,ptr --aux_mode last \
        --hops_schedule --L_ge_hops --d 256 --ffn 1024 --heads 8 --rope \
        --hops_max_train 2"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu "$P" -u loopgate.py --tag "$tag" --out "$OUT" $COMMON "$@" \
    > "$OUT/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$OUT/queue9.status"
}

echo "START $(date +%H:%M:%S)" > "$OUT/queue9.status"
( run 0 r9_rot_lr10_s0  --variant loop_gated --gate_mode rot --gate_lr_mult 10  --gate_wd 0 --seed 0
  run 0 r9_rot_lr10_s1  --variant loop_gated --gate_mode rot --gate_lr_mult 10  --gate_wd 0 --seed 1 ) &
( run 1 r9_rot_lr100_s0 --variant loop_gated --gate_mode rot --gate_lr_mult 100 --gate_wd 0 --seed 0
  run 1 r9_none_s0       --variant loop_fixed --seed 0 ) &
( run 2 r9_add_s0        --variant loop_fixed --step_emb sine --seed 0
  run 2 r9_none_s1       --variant loop_fixed --seed 1 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$OUT/queue9.status"
