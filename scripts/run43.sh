#!/bin/bash
# What continued pretraining left of code and commonsense.
#
# Section 16 scored these checkpoints on GSM8K in the corpus's own format and
# found the chat format gone. This scores what a corpus of web text and maths
# was supposed to leave alone: HumanEval and MBPP in code-only mode (320 tokens,
# as in section 12) and three commonsense sets by log-likelihood (400 problems
# each), for the base model and every checkpoint of run37 and run41. The loop
# arms and the control go through the same pass, so the damage can be read off
# the control and any difference off the loops.
#
# It starts when the first loop arm of run41 has freed its card, and scores the
# run41 checkpoints once that queue is finished.
P=python3
V=/data1/wangyue/hy4-flash-l40/venv/bin/python
cd /data/wangyue/code/loopgate || exit 1
G=${1:-1}
E=/data/wangyue/runs/pretrain_damage
Q=/data/wangyue/runs/rep_l40/queue41.status
mkdir -p "$E"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

score_all() {
  for m in /data/wangyue/models/loopgate_qwen3-1.7b /data/wangyue/runs/pretrain1/ckpt/*/ \
           /data/wangyue/runs/rep_l40/ckpt/*/; do
    m=${m%/}; name=$(basename "$m")
    [ -f "$E/done_$name" ] && continue
    for b in humaneval mbpp; do
      d="$E/${name}_$b"; mkdir -p "$d"
      cp /data/wangyue/runs/code2/eval_code_$b/prompts.jsonl "$d/"
      CUDA_VISIBLE_DEVICES=$G $V -W ignore code_bench.py gen --dir "$d" --model "$m" --max_tokens 320 \
        > "$d/gen.log" 2>&1
      $P code_bench.py score --dir "$d" > "$d/score.txt" 2>&1
    done
    CUDA_VISIBLE_DEVICES=$G $P eval_mc.py --model "$m" --limit 400 > "$E/mc_$name.log" 2>&1
    touch "$E/done_$name"
    echo "$name | HE $(grep -o '"acc": {[^}]*}' "$E/${name}_humaneval/score.txt") " \
          "MBPP $(grep -o '"acc": {[^}]*}' "$E/${name}_mbpp/score.txt") | " \
          "$(grep -E '^(arc_easy|hellaswag|winogrande)' "$E/mc_$name.log" | awk '{printf "%s %s/%s  ", $1, $3, $6}')" \
          >> "$Q43"
  done
}
Q43=$E/queue43.status

until grep -qE "^(PT|EVAL FAILED) l_17_21_s1 " "$Q" 2>/dev/null; do sleep 60; done
echo "START $(date +%H:%M:%S)" > "$Q43"
score_all
echo "RUN37 DONE $(date +%H:%M:%S)" >> "$Q43"
until grep -q "ALL DONE" "$Q" 2>/dev/null; do sleep 60; done
score_all
echo "ALL DONE $(date +%H:%M:%S)" >> "$Q43"
