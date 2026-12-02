#!/bin/bash
# Is the loop's lead under AdamW its schedule, or the pass?
#
# Take the second pass out of a trained loop checkpoint and the loss moves by
# 0.0002-0.0003 nats; the lead over the control is 0.003. So the lead sits in
# the 28 layers the two arms share, and two things could put it there. The loop
# arm's cosine schedule is 12% shorter, so at equal steps it runs at a lower
# rate (0.585 against 0.670 of peak at step 6000) and AdamW's loss is sensitive
# to the rate in that phase. Or training next to a nearly closed pass changes
# how the base layers learn.
#
# c12: the dense model for 12,207 steps, the loop arm's own schedule, so that
# loop against c12 differs in the pass alone. fz: the loop with its gate frozen
# at zero, which is the dense model in the loop's code path, the noise floor
# of that comparison. Seed 1 starts now on the card that is free; seed 2 and fz
# of seed 1 start when run44 has freed its cards.
P=python3
V=/data1/wangyue/hy4-flash-l40/venv/bin/python
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/mech_l40
C=/data/wangyue/runs/cache
D=/data/wangyue/datasets/mix
mkdir -p "$O/ckpt" "$O/eval/pt"
cp -n /data/wangyue/runs/pretrain1/eval/pt/pt_prompts.jsonl "$O/eval/pt/"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu $P -u retrofit2.py --tag "$tag" \
      --model /data/wangyue/models/loopgate_qwen3-1.7b --train $D/train.parquet --valid $D/valid.parquet \
      --train_cache $C/cache_mix_train_512.pt --valid_cache $C/cache_mix_valid_512.pt --out $O \
      --optim adamw --lr 1e-5 --amp --compile --micro_bs 4 --bs 8 --block 512 \
      --max_train_blocks 160000 --eval_blocks 256 --eval_bs 4 --eval_every 500 --sched cosine --warmup 366 \
      --sequential --eval_depths 0 --export_dir $O/ckpt --steps 12207 --export_at 12207 "$@" > "$O/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$O/queue46.status"
}

echo "START $(date +%H:%M:%S)" > "$O/queue46.status"
run 7 c12_ctrl_s1 --variant control --seed 1 &
until grep -q "ALL DONE" /data/wangyue/runs/lr_l40/queue44.status 2>/dev/null; do sleep 60; done
echo "CARDS FREE $(date +%H:%M:%S)" >> "$O/queue46.status"
run 0 fz_17_21_s1 --variant mid_zero --gate_lr_mult 0 --loop_start 17 --loop_end 21 --loops 2 --seed 1 &
run 1 c12_ctrl_s2 --variant control --seed 2 &
run 2 fz_17_21_s2 --variant mid_zero --gate_lr_mult 0 --loop_start 17 --loop_end 21 --loops 2 --seed 2 &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$O/queue46.status"
