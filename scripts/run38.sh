#!/bin/bash
# Evaluate the pretraining-style arms: maths, code and commonsense, on the same
# problems as the base model.
#
# GSM8K: all 1319 test problems, greedy, decoded once to 8192 tokens with vLLM
# and scored at 3072, 6144 and 8192 (section 14). HumanEval (164) and MBPP (247)
# twice: in code-only mode, as in section 12, and in thinking mode to 8192, which
# is where a gain from serial depth would have to appear. Commonsense by log-likelihood, 400
# problems each (eval_mc.py). The base model is scored in the same pass, so the
# comparison does not depend on numbers from earlier runs.
#
# Waits for run37, then uses three GPUs. The checkpoints are plain Qwen3 files
# with the second pass's gates folded into its output projections.
P=python3
VLLM=/data1/wangyue/hy4-flash-l40/venv/bin/python
cd /data/wangyue/code/loopgate || exit 1
O=/data/wangyue/runs/pretrain1
E=$O/eval
BASE=/data/wangyue/models/loopgate_qwen3-1.7b
mkdir -p "$E"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

until grep -q "ALL DONE" "$O/queue37.status" 2>/dev/null; do sleep 60; done
echo "EVAL START $(date +%H:%M:%S)" > "$O/queue38.status"

cp -n /data/wangyue/runs/gsm8k3/eval/test_prompts.jsonl "$E/" 2>/dev/null \
  || $P eval_gsm_vllm.py render --out "$E"
mkdir -p "$E/gsm8k"
cp -n /data/wangyue/runs/gsm8k3/eval/test_prompts.jsonl "$E/gsm8k/" 2>/dev/null

MODELS=("$BASE")
for ck in "$O"/ckpt/*/; do MODELS+=("${ck%/}"); done

gpu_of() { echo 0 1 2 | cut -d" " -f$1; }
i=0
for m in "${MODELS[@]}"; do
  name=$(basename "$m")
  g=$(gpu_of $((i % 3 + 1)))
  (
    CUDA_VISIBLE_DEVICES=$g $VLLM -W ignore eval_gsm_vllm.py gen --out "$E/gsm8k" --model "$m" \
      > "$E/gsm8k/$name.gen.log" 2>&1 \
      && $P eval_gsm_vllm.py score --out "$E/gsm8k" --model "$m" > "$E/gsm8k/$name.score.txt" 2>&1 \
      && echo "GSM $name $(tail -1 "$E/gsm8k/$name.score.txt" | cut -c1-240)" >> "$O/queue38.status"
  ) &
  i=$((i + 1))
  [ $((i % 3)) = 0 ] && wait
done
wait

i=0
for m in "${MODELS[@]}"; do
  name=$(basename "$m")
  g=$(gpu_of $((i % 3 + 1)))
  (
    for b in humaneval mbpp; do
      d="$E/${name}_$b"; mkdir -p "$d"
      cp /data/wangyue/runs/code2/eval_code_$b/prompts.jsonl "$d/"
      CUDA_VISIBLE_DEVICES=$g $VLLM -W ignore code_bench.py gen --dir "$d" --model "$m" --max_tokens 320 \
        > "$d/gen.log" 2>&1
      $P code_bench.py score --dir "$d" > "$d/score.txt" 2>&1
      echo "CODE $name $b $(tail -1 "$d/score.txt" | cut -c1-140)" >> "$O/queue38.status"
    done
    CUDA_VISIBLE_DEVICES=$g $P eval_mc.py --model "$m" --limit 400 > "$E/mc_$name.log" 2>&1
    echo "MC $name $(grep -E '^(arc_easy|hellaswag|winogrande)' "$E/mc_$name.log" | awk '{printf "%s %s ", $1, $3}')" >> "$O/queue38.status"
  ) &
  i=$((i + 1))
  [ $((i % 3)) = 0 ] && wait
done
wait

# the same two benchmarks in thinking mode, decoded to 8192 tokens. The base
# model scores lower this way (0.457 against 0.634 on HumanEval) but the extra
# pass is meant to buy serial computation, which one-shot code generation does
# not use; this is where a loop would have to show up.
i=0
for m in "${MODELS[@]}"; do
  name=$(basename "$m")
  g=$(gpu_of $((i % 3 + 1)))
  (
    for b in humaneval mbpp; do
      d="$E/think_${name}_$b"; mkdir -p "$d"
      cp /data/wangyue/runs/code2/eval_think_$b/prompts.jsonl "$d/"
      CUDA_VISIBLE_DEVICES=$g $VLLM -W ignore code_bench.py gen --dir "$d" --model "$m" \
        --max_tokens 8192 --max_model_len 8704 > "$d/gen.log" 2>&1
      $P code_bench.py score --dir "$d" --thinking --caps 2048,4096,8192 > "$d/score.txt" 2>&1
      echo "THINK $name $b $(tail -1 "$d/score.txt" | cut -c1-260)" >> "$O/queue38.status"
    done
  ) &
  i=$((i + 1))
  [ $((i % 3)) = 0 ] && wait
done
wait
echo "ALL DONE $(date +%H:%M:%S)" >> "$O/queue38.status"
