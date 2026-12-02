#!/bin/bash
# The same question under Adafactor: does the loop's deficit survive a rate?
#
# At lr 1e-5 the loop is 0.003 behind the control at equal FLOPs on both seeds
# (run40, run42) and level with it at equal steps. Half and double the rate for
# both arms, seed 1, the run40 recipe (fp32 weights, gradient checkpointing,
# which is what fits on a 24GB card). The third card runs the two lr 2e-5 arms
# one after the other.
P=/data/wangyue/venvs/vllm/bin/python
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/rep4090
C=/data/wangyue/runs/cache
D=/data/wangyue/datasets/mix
mkdir -p "$O/ckpt" "$O/eval/pt"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8

run() {
  gpu=$1; tag=$2; lr=$3; last=$4; shift 4
  CUDA_VISIBLE_DEVICES=$gpu $P -u retrofit2.py --tag "$tag" --lr "$lr" \
      --model /data/wangyue/models/loopgate_qwen3-1.7b --train $D/train.parquet --valid $D/valid.parquet \
      --train_cache $C/cache_mix_train_512.pt --valid_cache $C/cache_mix_valid_512.pt --out $O \
      --optim adafactor --gate_lr_mult 30 --amp --grad_ckpt --bs 8 --block 512 \
      --max_train_blocks 160000 --eval_blocks 256 --eval_bs 4 --eval_every 500 --sched cosine --warmup 366 \
      --sequential --eval_depths 0 --export_dir $O/ckpt --seed 1 "$@" > "$O/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$O/queue45.status"
  ck=$O/ckpt/${tag}_s$last
  if [ -f "$ck/model.safetensors" ]; then
    CUDA_VISIBLE_DEVICES=$gpu $P -W ignore eval_gsm_pt.py gen --out "$O/eval/pt" --model "$ck" \
        > "$O/eval/$tag.gen.log" 2>&1 \
      && $P eval_gsm_pt.py score --out "$O/eval/pt" --model "$ck" > "$O/eval/$tag.score.txt" 2>&1 \
      && echo "PT $tag $(tail -1 "$O/eval/$tag.score.txt" | cut -c1-200)" >> "$O/queue45.status" \
      || echo "EVAL FAILED $tag" >> "$O/queue45.status"
  fi
}

echo "START $(date +%H:%M:%S)" > "$O/queue45.status"
( run 0 r4_ctrl_d5   5e-6 13950 --variant control   --steps 13950 --export_at 13950 ) &
( run 1 r4_17_21_d5  5e-6 12207 --variant mid_zero --loop_start 17 --loop_end 21 --loops 2 --steps 12207 --export_at 12207 ) &
( run 2 r4_17_21_d20 2e-5 12207 --variant mid_zero --loop_start 17 --loop_end 21 --loops 2 --steps 12207 --export_at 12207
  run 2 r4_ctrl_d20  2e-5 13950 --variant control   --steps 13950 --export_at 13950 ) &
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$O/queue45.status"
