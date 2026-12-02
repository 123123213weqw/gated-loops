#!/bin/bash
# Does the loop's gain under AdamW survive a learning rate?
#
# At lr 1e-5 the loop is 0.003 nats ahead of the control at equal FLOPs on
# three seeds (run37, run41), and 0.003 behind under Adafactor on two (run40,
# run42). No arm's rate was ever tuned, and the optimizer alone moves the
# control by 0.045, fifteen times the loop effect. This runs both arms at half
# and double the rate, seed 1, same compiled configuration as run41. If the
# two response curves stay 0.003 apart the effect is real under AdamW; if
# they cross, the sign of the comparison was a property of the rate.
P=python3
V=/data1/wangyue/hy4-flash-l40/venv/bin/python
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/lr_l40
C=/data/wangyue/runs/cache
D=/data/wangyue/datasets/mix
mkdir -p "$O/ckpt" "$O/eval/pt"
cp -n /data/wangyue/runs/pretrain1/eval/pt/pt_prompts.jsonl "$O/eval/pt/"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run() {
  gpu=$1; tag=$2; lr=$3; last=$4; shift 4
  CUDA_VISIBLE_DEVICES=$gpu $P -u retrofit2.py --tag "$tag" --lr "$lr" \
      --model /data/wangyue/models/loopgate_qwen3-1.7b --train $D/train.parquet --valid $D/valid.parquet \
      --train_cache $C/cache_mix_train_512.pt --valid_cache $C/cache_mix_valid_512.pt --out $O \
      --optim adamw --gate_lr_mult 30 --amp --compile --micro_bs 4 --bs 8 --block 512 \
      --max_train_blocks 160000 --eval_blocks 256 --eval_bs 4 --eval_every 500 --sched cosine --warmup 366 \
      --sequential --eval_depths 0 --export_dir $O/ckpt --seed 1 "$@" > "$O/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$O/queue44.status"
  ck=$O/ckpt/${tag}_s$last
  if [ -f "$ck/model.safetensors" ]; then
    CUDA_VISIBLE_DEVICES=$gpu $V -W ignore eval_gsm_pt.py gen --out "$O/eval/pt" --model "$ck" \
        > "$O/eval/$tag.gen.log" 2>&1 \
      && $P eval_gsm_pt.py score --out "$O/eval/pt" --model "$ck" > "$O/eval/$tag.score.txt" 2>&1 \
      && echo "PT $tag $(tail -1 "$O/eval/$tag.score.txt" | cut -c1-200)" >> "$O/queue44.status" \
      || echo "EVAL FAILED $tag" >> "$O/queue44.status"
  fi
}

echo "START $(date +%H:%M:%S)" > "$O/queue44.status"
( run 0 k_ctrl_a5   5e-6 13950 --variant control   --steps 13950 --export_at 13950 ) &
( run 1 k_17_21_a5  5e-6 12207 --variant mid_zero --loop_start 17 --loop_end 21 --loops 2 --steps 12207 --export_at 12207 ) &
( run 2 k_ctrl_a20  2e-5 13950 --variant control   --steps 13950 --export_at 13950 ) &
( run 3 k_17_21_a20 2e-5 12207 --variant mid_zero --loop_start 17 --loop_end 21 --loops 2 --steps 12207 --export_at 12207 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$O/queue44.status"
