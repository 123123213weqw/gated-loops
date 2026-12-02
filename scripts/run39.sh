#!/bin/bash
# The gate the model decides with, instead of a fixed vector.
#
# run37 gave the second pass one vector per branch, the same for every input: it
# can only learn "use a little more of this pass", not "use it here and not
# there". Here the vector is computed from the hidden state,
# tanh(W2 silu(W1 LN(h))), with W2 zero so the model starts as the dense model.
# If the model has any use for deciding depth per input, this is where it shows.
#
# Both arms read the same shuffled order as the control of run37 (seed 0), so
# they compare with it at equal steps (12,207) and at equal FLOPs (against the
# control's step 13,950). No export: a gate that depends on the input does not
# fold into the weights, so accuracy would need a gate-aware decoder; the loss
# curves decide whether that is worth building.
P=python3
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/gatein1
C=/data/wangyue/runs/cache
D=/data/wangyue/datasets/mix
mkdir -p "$O"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--model /data/wangyue/models/loopgate_qwen3-1.7b --train $D/train.parquet --valid $D/valid.parquet \
   --train_cache $C/cache_mix_train_512.pt --valid_cache $C/cache_mix_valid_512.pt --out $O \
   --optim adamw --lr 1e-5 --gate_lr_mult 30 --gate_rank 64 --amp --grad_ckpt --bs 8 --block 512 \
   --max_train_blocks 160000 --eval_blocks 256 --eval_bs 4 --eval_every 500 --sched cosine --warmup 366 \
   --sequential --eval_depths 0 --steps 12207 --seed 0"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu $P -u retrofit2.py --tag "$tag" $COMMON --variant mid_zero_in "$@" \
    > "$O/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$O/queue39.status"
}

echo "START $(date +%H:%M:%S)" > "$O/queue39.status"
( run 3 gi_17_21_s0 --loop_start 17 --loop_end 21 --loops 2 ) &
( run 7 gi_2_6_s0   --loop_start 2  --loop_end 6  --loops 2 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$O/queue39.status"
