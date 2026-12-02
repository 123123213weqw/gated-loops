#!/bin/bash
# Continued training the pretraining way, with the extra pass behind a gate
# that starts at zero.
#
# What was wrong with every earlier retrofit: the data was narrow, so training
# reshaped the model (HumanEval -12.5 after 849 MBPP solutions; on TinyStories
# 25k tokens at lr 1e-5 took 0.5 nats off and 4 points off HumanEval), and the
# loop was broken the moment it was inserted (+0.08 to +0.25 nats), so training
# had to repair it before it could say anything.
#
# Here the corpus is broad (FineWeb with a fifth of the tokens being orca-math,
# 80.7M tokens, read once in a shuffled order), the learning rate warms up over
# 366 steps, and the second pass of the block is multiplied by a vector that is
# zero at the start: at step 0 the looped model is the dense model to the last
# digit (both 2.7057 on 256 validation blocks). The gate is the reading: if the
# extra pass is worth anything the gate leaves zero, and by how much says how
# much. Validation runs in bfloat16, the model that gets exported.
#
#   p_ctrl    dense, 13,950 steps (57M tokens)
#   p_2_6     block 2:6 twice, 12,207 steps (50M tokens)
#   p_17_21   block 17:21 twice, 12,207 steps
# Equal FLOPs: 12,207 x 32 = 13,950 x 28 passes. Equal tokens: step 12,207 of
# the dense arm against the end of a loop arm; both are exported.
P=python3
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/pretrain1
C=/data/wangyue/runs/cache
D=/data/wangyue/datasets/mix
mkdir -p "$O/ckpt" "$O/eval"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--model /data/wangyue/models/loopgate_qwen3-1.7b --train $D/train.parquet --valid $D/valid.parquet \
   --train_cache $C/cache_mix_train_512.pt --valid_cache $C/cache_mix_valid_512.pt --out $O \
   --optim adamw --lr 1e-5 --gate_lr_mult 30 --amp --grad_ckpt --bs 8 --block 512 \
   --max_train_blocks 160000 --eval_blocks 256 --eval_bs 4 --eval_every 500 --sched cosine --warmup 366 \
   --sequential --eval_depths 0 --export_dir $O/ckpt"
LOOP=12207
DENSE=13950

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu $P -u retrofit2.py --tag "$tag" $COMMON "$@" > "$O/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$O/queue37.status"
}

echo "START $(date +%H:%M:%S)" > "$O/queue37.status"
( run 0 p_ctrl_s0  --variant control   --steps $DENSE --export_at 12207,13950 --seed 0 ) &
( run 1 p_2_6_s0   --variant mid_zero --loop_start 2  --loop_end 6  --loops 2 --steps $LOOP --export_at 12207 --seed 0 ) &
( run 2 p_17_21_s0 --variant mid_zero --loop_start 17 --loop_end 21 --loops 2 --steps $LOOP --export_at 12207 --seed 0 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$O/queue37.status"
