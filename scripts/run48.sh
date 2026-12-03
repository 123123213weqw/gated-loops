#!/bin/bash
# The loop's 0.010 lead at lr 2e-5: is it the loop, or the shorter schedule?
#
# At 1e-5 the lead vanishes when the dense model is trained on the loop's own
# schedule (run46). The lead is larger the further the rate sits above the best
# one, 0.0103 at 2e-5, and the reading of run44 was that a loop arm takes 12%
# fewer steps, which at a too-high rate is worth about 12% less rate. That was
# an inference from the control's response curve. This runs the dense model on
# the loop's schedule at 2e-5 and at 5e-6, to read it off directly at the rate
# where the lead is largest and at the rate where it is nothing. Same
# configuration as run44, seed 1; starts when run46 has freed its cards.
P=python3
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/mech_l40
C=/data/wangyue/runs/cache
D=/data/wangyue/datasets/mix
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run() {
  gpu=$1; tag=$2; lr=$3
  CUDA_VISIBLE_DEVICES=$gpu $P -u retrofit2.py --tag "$tag" --lr "$lr" \
      --model /data/wangyue/models/loopgate_qwen3-1.7b --train $D/train.parquet --valid $D/valid.parquet \
      --train_cache $C/cache_mix_train_512.pt --valid_cache $C/cache_mix_valid_512.pt --out $O \
      --optim adamw --amp --compile --micro_bs 4 --bs 8 --block 512 \
      --max_train_blocks 160000 --eval_blocks 256 --eval_bs 4 --eval_every 500 --sched cosine --warmup 366 \
      --sequential --eval_depths 0 --export_dir $O/ckpt --steps 12207 --export_at 12207 --seed 1 \
      --variant control > "$O/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$O/queue48.status"
}

echo "START $(date +%H:%M:%S)" > "$O/queue48.status"
until grep -q "ALL DONE" "$O/queue46.status" 2>/dev/null; do sleep 60; done
echo "CARDS FREE $(date +%H:%M:%S)" >> "$O/queue48.status"
run 0 c12_ctrl_a20_s1 2e-5 &
run 1 c12_ctrl_a5_s1 5e-6 &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$O/queue48.status"
