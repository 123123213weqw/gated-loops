#!/bin/bash
# Where the loop goes, on math instead of narrative text.
#
# Qwen3-1.7B, thinking mode, fine-tuned on its own correct GSM8K traces, as in
# section 14, with the four 4-layer windows of section 13. Three differences
# from run30/31:
#   * 500 traces held out (was 200) and the loss on each one logged, so two runs
#     can be compared trace by trace;
#   * 400 steps for every arm: the loop's step 350 is the equal-FLOPs point
#     (350 x 32 = 400 x 28 passes), step 400 the equal-steps one. Both exported;
#   * accuracy on all 1319 test problems with vLLM on the exported files (the
#     in-process decode needed 5 hours per checkpoint for that).
# Two seeds, one seed per wave, five GPUs. Then every exported file is decoded.
P=python3
VLLM=/data1/wangyue/hy4-flash-l40/venv/bin/python
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/gsm8k3
T=/data/wangyue/runs/gsm8k2/traces.jsonl
mkdir -p "$O/ckpt" "$O/val" "$O/eval"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D="--traces $T --out $O/think_results.jsonl --lr 1e-5 --steps 400 --val_traces 500 \
   --val_every 50 --limit 0 --export_dir $O/ckpt"

train() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu $P -u sft_think.py --tag "$tag" $D \
    --val_log "$O/val/$tag.jsonl" "$@" > "$O/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$O/queue35.status"
}

echo "START $(date +%H:%M:%S)" > "$O/queue35.status"
cp -n /data/wangyue/runs/gsm8k3/eval_base/test_prompts.jsonl "$O/eval/" 2>/dev/null \
  || $P eval_gsm_vllm.py render --out "$O/eval"
for s in 0 1; do
  ( train 0 m_dense_s$s --variant dense --export_at 400 --seed $s ) &
  ( train 1 m_2_6_s$s   --variant loop --lo 2  --hi 6  --loops 2 --export_at 350,400 --seed $s ) &
  ( train 2 m_5_9_s$s   --variant loop --lo 5  --hi 9  --loops 2 --export_at 350,400 --seed $s ) &
  ( train 3 m_9_13_s$s  --variant loop --lo 9  --hi 13 --loops 2 --export_at 350,400 --seed $s ) &
  ( train 7 m_17_21_s$s --variant loop --lo 17 --hi 21 --loops 2 --export_at 350,400 --seed $s ) &
  wait
  echo "WAVE $s done $(date +%H:%M:%S)" >> "$O/queue35.status"
done

# every exported checkpoint through vLLM, five at a time
n=0
for ck in "$O"/ckpt/*/; do
  gpu=$(echo 0 1 2 3 7 | cut -d" " -f$((n % 5 + 1)))
  name=$(basename "$ck")
  ( CUDA_VISIBLE_DEVICES=$gpu $VLLM -W ignore eval_gsm_vllm.py gen --out "$O/eval" --model "$ck" \
      > "$O/eval/$name.gen.log" 2>&1 \
    && $P eval_gsm_vllm.py score --out "$O/eval" --model "$ck" >> "$O/eval/scores.txt" 2>&1 \
    && echo "SCORED $name $(date +%H:%M:%S)" >> "$O/queue35.status" ) &
  n=$((n + 1))
  if [ $((n % 5)) = 0 ]; then wait; fi
done
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$O/queue35.status"
