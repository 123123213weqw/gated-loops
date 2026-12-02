#!/bin/bash
# Where the loop goes, on code instead of narrative text.
#
# Same design as run35 (math), with the model's own correct code instead of its
# own correct arithmetic:
#   * 427 MBPP training problems (the full train + validation splits, minus the
#     37 whose reference solution does not pass its own tests); 32 samples each
#     at temperature 0.8 in code-only mode, of which the ones that pass the
#     tests are kept, at most 4 distinct per problem;
#   * fine-tuning as for math: AdamW 1e-5, 400 steps of 16 traces, the loss on
#     the generated tokens only; the loop's step 350 is the equal-FLOPs point;
#   * held out by problem, not by trace, so the held-out loss is on solutions to
#     problems never trained on;
#   * pass@1 on HumanEval (164) and the 247 MBPP test problems whose reference
#     solution passes, greedy, with vLLM on the exported files.
# Code-only rather than thinking mode: the base model scores 0.634 against 0.354
# on HumanEval in the two modes, and 41% of its thinking traces hit the cap.
# Waits for run35 to release the cards.
P=python3
VLLM=/data1/wangyue/hy4-flash-l40/venv/bin/python
BASE=/data/wangyue/models/loopgate_qwen3-1.7b
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/code2/exp
R=/data/wangyue/runs/code2
T=$O/traces.jsonl
mkdir -p "$O/ckpt" "$O/val" "$O/eval"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

until grep -q "ALL DONE" /data/wangyue/runs/gsm8k3/queue35.status 2>/dev/null; do sleep 60; done
echo "START $(date +%H:%M:%S)" > "$O/queue36.status"

# 1. the model's own correct solutions
if [ ! -s "$T" ]; then
  CUDA_VISIBLE_DEVICES=0 $VLLM -W ignore code_bench.py gen --dir "$R/train_code" --model $BASE \
    --n 32 --temperature 0.8 --max_tokens 320 --seed 0 > "$O/gen_traces.log" 2>&1 \
    && $P code_bench.py filter --dir "$R/train_code" --out "$T" --per_problem 4 >> "$O/gen_traces.log" 2>&1
  echo "TRACES $(tail -1 "$O/gen_traces.log")" >> "$O/queue36.status"
fi
[ -s "$T" ] || { echo "FAILED no traces $(date +%H:%M:%S)" >> "$O/queue36.status"; exit 1; }

# 2. six steps end to end before anything long
S=$O/smoke
rm -rf "$S"; mkdir -p "$S/ckpt" "$S/eval/humaneval"
CUDA_VISIBLE_DEVICES=0 $P -u sft_think.py --tag smoke_c --variant loop --lo 9 --hi 13 --loops 2 \
  --traces "$T" --thinking 0 --out "$S/res.jsonl" --steps 6 --val_every 3 --val_traces 20 --limit 0 \
  --val_log "$S/val.jsonl" --export_at 6 --export_dir "$S/ckpt" --seed 0 > "$S/train.log" 2>&1 \
  && [ -f "$S/ckpt/smoke_c_s6/config.json" ] \
  && cp "$R/eval_code_humaneval/prompts.jsonl" "$S/eval/humaneval/" \
  && CUDA_VISIBLE_DEVICES=0 $VLLM -W ignore code_bench.py gen --dir "$S/eval/humaneval" \
       --model "$S/ckpt/smoke_c_s6" --max_tokens 320 --limit 0 > "$S/eval/gen.log" 2>&1 \
  && $P code_bench.py score --dir "$S/eval/humaneval" > "$S/eval/score.txt" 2>&1
if [ -s "$S/eval/score.txt" ]; then
  echo "SMOKE OK $(tail -1 "$S/eval/score.txt")" >> "$O/queue36.status"
else
  echo "FAILED smoke $(date +%H:%M:%S); see $S" >> "$O/queue36.status"; exit 1
fi

# 3. five arms, two seeds
D="--traces $T --thinking 0 --out $O/think_results.jsonl --lr 1e-5 --steps 400 --val_traces 200 \
   --val_every 50 --limit 0 --export_dir $O/ckpt"
train() {
  gpu=$1; tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu $P -u sft_think.py --tag "$tag" $D \
    --val_log "$O/val/$tag.jsonl" "$@" > "$O/$tag.log" 2>&1
  echo "DONE $tag $(date +%H:%M:%S)" >> "$O/queue36.status"
}
for s in 0 1; do
  ( train 0 k_dense_s$s --variant dense --export_at 400 --seed $s ) &
  ( train 1 k_2_6_s$s   --variant loop --lo 2  --hi 6  --loops 2 --export_at 350,400 --seed $s ) &
  ( train 2 k_5_9_s$s   --variant loop --lo 5  --hi 9  --loops 2 --export_at 350,400 --seed $s ) &
  ( train 3 k_9_13_s$s  --variant loop --lo 9  --hi 13 --loops 2 --export_at 350,400 --seed $s ) &
  ( train 7 k_17_21_s$s --variant loop --lo 17 --hi 21 --loops 2 --export_at 350,400 --seed $s ) &
  wait
  echo "WAVE $s done $(date +%H:%M:%S)" >> "$O/queue36.status"
done

# 4. every exported file on both benchmarks
jobs=()
for ck in "$O"/ckpt/*/; do
  name=$(basename "$ck")
  for b in humaneval mbpp; do
    e="$O/eval/${name}_$b"; mkdir -p "$e"
    cp "$R/eval_code_$b/prompts.jsonl" "$e/"
    jobs+=("$ck|$name|$b|$e")
  done
done
n=0
for j in "${jobs[@]}"; do
  IFS='|' read -r ck name b e <<< "$j"
  gpu=$(echo 0 1 2 3 7 | cut -d" " -f$((n % 5 + 1)))
  ( CUDA_VISIBLE_DEVICES=$gpu $VLLM -W ignore code_bench.py gen --dir "$e" --model "$ck" --max_tokens 320 \
      > "$e/gen.log" 2>&1 \
    && $P code_bench.py score --dir "$e" > "$e/score.txt" 2>&1 \
    && echo "SCORED $name $b $(tail -1 "$e/score.txt")" >> "$O/queue36.status" ) &
  n=$((n + 1))
  if [ $((n % 5)) = 0 ]; then wait; fi
done
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$O/queue36.status"
