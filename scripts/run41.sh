#!/bin/bash
# Three seeds of the zero-gated loop, under the fast configuration.
#
# run37 found the loop 0.003 nats ahead of its control at equal FLOPs on seed
# 0 (AdamW, L40). On seed 1, on the 4090s with Adafactor, it was 0.0027 behind
# (run40). Those two differ in seed and in optimizer, so this holds the
# optimizer and varies the seed, with every arm under the same arithmetic as
# each other: torch.compile, no gradient checkpointing, the batch of 8 split
# into two forwards of 4, which reads the same blocks in the same order as the
# old configuration and so compares with run37 step for step.
#
# GPU 7 runs the seed-0 pair one after the other, so that seed 0 is also
# measured under this arithmetic: against run37 it gives the size of the noise
# that the arithmetic alone introduces. Each arm ends with GSM8K in the corpus's
# own format (eval_gsm_pt.py), as run37's arms were scored.
P=python3
V=/data1/wangyue/hy4-flash-l40/venv/bin/python
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/rep_l40
C=/data/wangyue/runs/cache
D=/data/wangyue/datasets/mix
mkdir -p "$O/ckpt" "$O/eval/pt"
cp -n /data/wangyue/runs/pretrain1/eval/pt/pt_prompts.jsonl "$O/eval/pt/"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--model /data/wangyue/models/loopgate_qwen3-1.7b --train $D/train.parquet --valid $D/valid.parquet \
   --train_cache $C/cache_mix_train_512.pt --valid_cache $C/cache_mix_valid_512.pt --out $O \
   --optim adamw --lr 1e-5 --gate_lr_mult 30 --amp --compile --micro_bs 4 --bs 8 --block 512 \
   --max_train_blocks 160000 --eval_blocks 256 --eval_bs 4 --eval_every 500 --sched cosine --warmup 366 \
   --sequential --eval_depths 0 --export_dir $O/ckpt"

run() {
  gpu=$1; tag=$2; last=$3; shift 3
  CUDA_VISIBLE_DEVICES=$gpu $P -u retrofit2.py --tag "$tag" $COMMON "$@" > "$O/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$O/queue41.status"
  ck=$O/ckpt/${tag}_s$last
  if [ -f "$ck/model.safetensors" ]; then
    CUDA_VISIBLE_DEVICES=$gpu $V -W ignore eval_gsm_pt.py gen --out "$O/eval/pt" --model "$ck" \
        > "$O/eval/$tag.gen.log" 2>&1 \
      && $P eval_gsm_pt.py score --out "$O/eval/pt" --model "$ck" > "$O/eval/$tag.score.txt" 2>&1 \
      && echo "PT $tag $(tail -1 "$O/eval/$tag.score.txt" | cut -c1-200)" >> "$O/queue41.status" \
      || echo "EVAL FAILED $tag" >> "$O/queue41.status"
  fi
}

echo "START $(date +%H:%M:%S)" > "$O/queue41.status"
( run 0 l_ctrl_s1  13950 --variant control   --steps 13950 --seed 1 --export_at 13950 ) &
( run 1 l_17_21_s1 12207 --variant mid_zero --loop_start 17 --loop_end 21 --loops 2 --steps 12207 --seed 1 --export_at 12207 ) &
( run 2 l_ctrl_s2  13950 --variant control   --steps 13950 --seed 2 --export_at 13950 ) &
( run 3 l_17_21_s2 12207 --variant mid_zero --loop_start 17 --loop_end 21 --loops 2 --steps 12207 --seed 2 --export_at 12207 ) &
( run 7 l_17_21_s0 12207 --variant mid_zero --loop_start 17 --loop_end 21 --loops 2 --steps 12207 --seed 0 --export_at 12207
  run 7 l_ctrl_s0  13950 --variant control   --steps 13950 --seed 0 --export_at 13950 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$O/queue41.status"
