#!/bin/bash
# Bracket the rate from below: AdamW at 2.5e-6, both arms.
#
# run44 found the dense control at 2.3116 with lr 5e-6 against 2.3312 at 1e-5
# and 2.3907 at 2e-5, and the loop level with it at 5e-6 (+0.0003 at equal
# FLOPs) where it had led by 0.0036 at 1e-5 and 0.0103 at 2e-5. So the loop's
# lead grows with how far the rate sits above the best one, and is nothing at
# the best rate tried. "Tried" is the word to settle: this runs both arms at
# half again, so that the comparison at each arm's best rate does not rest on
# an unbracketed end. Same configuration as run44, seed 1.
P=python3
V=/data1/wangyue/hy4-flash-l40/venv/bin/python
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/lr_l40
C=/data/wangyue/runs/cache
D=/data/wangyue/datasets/mix
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run() {
  gpu=$1; tag=$2; last=$3; shift 3
  CUDA_VISIBLE_DEVICES=$gpu $P -u retrofit2.py --tag "$tag" --lr 2.5e-6 \
      --model /data/wangyue/models/loopgate_qwen3-1.7b --train $D/train.parquet --valid $D/valid.parquet \
      --train_cache $C/cache_mix_train_512.pt --valid_cache $C/cache_mix_valid_512.pt --out $O \
      --optim adamw --gate_lr_mult 30 --amp --compile --micro_bs 4 --bs 8 --block 512 \
      --max_train_blocks 160000 --eval_blocks 256 --eval_bs 4 --eval_every 500 --sched cosine --warmup 366 \
      --sequential --eval_depths 0 --export_dir $O/ckpt --seed 1 "$@" > "$O/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$O/queue47.status"
  ck=$O/ckpt/${tag}_s$last
  if [ -f "$ck/model.safetensors" ]; then
    CUDA_VISIBLE_DEVICES=$gpu $V -W ignore eval_gsm_pt.py gen --out "$O/eval/pt" --model "$ck" \
        > "$O/eval/$tag.gen.log" 2>&1 \
      && $P eval_gsm_pt.py score --out "$O/eval/pt" --model "$ck" > "$O/eval/$tag.score.txt" 2>&1 \
      && echo "PT $tag $(tail -1 "$O/eval/$tag.score.txt" | cut -c1-200)" >> "$O/queue47.status" \
      || echo "EVAL FAILED $tag" >> "$O/queue47.status"
  fi
}

echo "START $(date +%H:%M:%S)" > "$O/queue47.status"
( run 3 k_ctrl_a25 13950 --variant control --steps 13950 --export_at 13950 ) &
# card 7 is busy with run46's first arm until it is done
( until grep -q "^DONE c12_ctrl_s1 " /data/wangyue/runs/mech_l40/queue46.status 2>/dev/null; do sleep 60; done
  run 7 k_17_21_a25 12207 --variant mid_zero --loop_start 17 --loop_end 21 --loops 2 --steps 12207 --export_at 12207 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$O/queue47.status"
