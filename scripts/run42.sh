#!/bin/bash
# Seed 0 with Adafactor, on the 4090s: the other half of the cross.
#
# run37 (seed 0, AdamW, L40) put the loop 0.003 ahead at equal FLOPs; run40
# (seed 1, Adafactor, 4090s) put it 0.0027 behind. This runs seed 0 with the
# run40 recipe, so that with run41 (seeds 0-2, AdamW) the seed and the
# optimizer come apart: if the Adafactor arms land together and the AdamW arms
# together, the optimizer decides; if the seeds scatter, the effect is noise.
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/rep4090
C=/data/wangyue/runs/cache
D=/data/wangyue/datasets/mix
mkdir -p "$O/ckpt" "$O/eval/pt"
# the rendered GSM8K prompts, 398KB, brought over from the L40: the test split
# is not in this machine's datasets directory
cp -n /data/wangyue/code/loopgate/scripts/pt_prompts.jsonl "$O/eval/pt/"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
COMMON="--model /data/wangyue/models/loopgate_qwen3-1.7b --train $D/train.parquet --valid $D/valid.parquet \
   --train_cache $C/cache_mix_train_512.pt --valid_cache $C/cache_mix_valid_512.pt --out $O \
   --optim adafactor --lr 1e-5 --gate_lr_mult 30 --amp --grad_ckpt --bs 8 --block 512 \
   --max_train_blocks 160000 --eval_blocks 256 --eval_bs 4 --eval_every 500 --sched cosine --warmup 366 \
   --sequential --eval_depths 0 --export_dir $O/ckpt"

run() {
  gpu=$1; tag=$2; last=$3; shift 3
  CUDA_VISIBLE_DEVICES=$gpu $P -u retrofit2.py --tag "$tag" $COMMON "$@" > "$O/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$O/queue42.status"
  ck=$O/ckpt/${tag}_s$last
  if [ -f "$ck/model.safetensors" ]; then
    CUDA_VISIBLE_DEVICES=$gpu $P -W ignore eval_gsm_pt.py gen --out "$O/eval/pt" --model "$ck" \
        > "$O/eval/$tag.gen.log" 2>&1 \
      && $P eval_gsm_pt.py score --out "$O/eval/pt" --model "$ck" > "$O/eval/$tag.score.txt" 2>&1 \
      && echo "PT $tag $(tail -1 "$O/eval/$tag.score.txt" | cut -c1-200)" >> "$O/queue42.status" \
      || echo "EVAL FAILED $tag" >> "$O/queue42.status"
  fi
}

echo "START $(date +%H:%M:%S)" > "$O/queue42.status"
( run 0 r4_ctrl_s0  13950 --variant control   --steps 13950 --seed 0 --export_at 13950 ) &
( run 1 r4_17_21_s0 12207 --variant mid_zero --loop_start 17 --loop_end 21 --loops 2 --steps 12207 --seed 0 --export_at 12207 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$O/queue42.status"
