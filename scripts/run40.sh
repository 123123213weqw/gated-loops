#!/bin/bash
# Seed 1 of the comparison, on the 4090s, while the L40 finishes its evaluation.
#
# Same corpus (rebuilt here from the same shards, 80.73M tokens, same 157,676
# blocks), same windows, same 12,207 / 13,950 steps, seed 1 instead of 0. The
# recipe differs where the 24GB card forces it: weights and optimizer in
# float32 with Adafactor (peak 17.7GB) instead of AdamW (27GB). So this asks
# whether the equal-FLOPs gain of run37 survives a different seed, not whether
# the run reproduces digit for digit.
#
# The cards have no peer-to-peer access, so data parallel across them is out
# (measured: 550 tok/s on two cards against 5,404 on one); one arm per card.
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/rep4090
C=/data/wangyue/runs/cache
D=/data/wangyue/datasets/mix
mkdir -p "$O"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
COMMON="--model /data/wangyue/models/loopgate_qwen3-1.7b --train $D/train.parquet --valid $D/valid.parquet \
   --train_cache $C/cache_mix_train_512.pt --valid_cache $C/cache_mix_valid_512.pt --out $O \
   --optim adafactor --lr 1e-5 --gate_lr_mult 30 --amp --grad_ckpt --bs 8 --block 512 \
   --max_train_blocks 160000 --eval_blocks 256 --eval_bs 4 --eval_every 500 --sched cosine --warmup 366 \
   --sequential --eval_depths 0 --seed 1"

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu $P -u retrofit2.py --tag "$tag" $COMMON "$@" > "$O/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$O/queue40.status"
}

echo "START $(date +%H:%M:%S)" > "$O/queue40.status"
( run 0 r4_ctrl_s1  --variant control   --steps 13950 ) &
( run 1 r4_17_21_s1 --variant mid_zero --loop_start 17 --loop_end 21 --loops 2 --steps 12207 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$O/queue40.status"
