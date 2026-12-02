#!/bin/bash
# Does the fast configuration train the same thing, faster?
#
# Two short runs of the loop arm, same seed and so the same blocks in the same
# order: the recipe of run37 (gradient checkpointing, batch 8 in one forward)
# and the fast one (torch.compile, the batch split into two forwards of 4, no
# checkpointing). Training and validation loss at the same steps should agree
# to the noise of bfloat16 arithmetic; the minutes should not.
#
#    bash scripts/smoke_compile.sh [GPU]
P=python3
GPU=${1:-7}
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/smoke_compile
C=/data/wangyue/runs/cache
D=/data/wangyue/datasets/mix
mkdir -p "$O"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--model /data/wangyue/models/loopgate_qwen3-1.7b --train $D/train.parquet --valid $D/valid.parquet \
   --train_cache $C/cache_mix_train_512.pt --valid_cache $C/cache_mix_valid_512.pt --out $O \
   --optim adamw --lr 1e-5 --gate_lr_mult 30 --amp --bs 8 --block 512 \
   --max_train_blocks 160000 --eval_blocks 256 --eval_bs 4 --eval_every 4 --sched cosine --warmup 366 \
   --sequential --eval_depths 0 --steps 12 --seed 0 \
   --variant mid_zero --loop_start 17 --loop_end 21 --loops 2"

CUDA_VISIBLE_DEVICES=$GPU $P -u retrofit2.py --tag slow $COMMON --grad_ckpt > "$O/slow.log" 2>&1
CUDA_VISIBLE_DEVICES=$GPU $P -u retrofit2.py --tag fast $COMMON --compile --micro_bs 4 > "$O/fast.log" 2>&1
for t in slow fast; do
  echo "== $t"; grep -vE "^\s+(W|I)\d{4}|warn" "$O/$t.log" | tail -8
done
