#!/bin/bash
# Run the jobs in a file as cards come free.
#
#   scripts/gpu_queue.sh JOBS "0 1 2 3 7" LOGDIR PYTHON [VLLM_PYTHON CKPT_DIR PROBLEMS_DIR]
#
# JOBS holds one job a line, "tag|arguments" for scratch_lm.py; blank lines and
# lines starting with # are skipped. A card counts as free when no training
# run or evaluation of this script is assigned to it (read from the processes'
# CUDA_VISIBLE_DEVICES, because an evaluation of these small models holds
# under 1.5GB and a run that has just started holds almost nothing yet), when
# it holds less than 1.5GB in total, and when it has been that way for 90
# seconds. So two queues polling the same cards do not both take one. Jobs
# start in the order of the file, one to a card. With VLLM_PYTHON and the
# directories given, each finished checkpoint is then asked to answer the
# held-out problems (scratch_eval.py) on the same card.
JOBS=$1; CARDS=$2; LOGDIR=$3; P=$4; VLLM=${5:-}; CKPT=${6:-}; PROB=${7:-}
cd "$(dirname "$0")/.." || exit 1
mkdir -p "$LOGDIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mapfile -t jobs < <(grep -v '^#' "$JOBS" | grep -v '^[[:space:]]*$')
if [ ${#jobs[@]} -eq 0 ]; then echo "QUEUE ABORT: no jobs read from $JOBS" >> "$LOGDIR/queue.status"; exit 1; fi
i=0
declare -A busy free_since


taken() {   # is a training run or an evaluation assigned to card $1?
  for p in $(pgrep -f "scratch_(lm|eval)\.py"); do
    tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -qx "CUDA_VISIBLE_DEVICES=$1" && return 0
  done
  return 1
}

echo "QUEUE START $(date +%H:%M:%S), ${#jobs[@]} jobs, cards $CARDS" >> "$LOGDIR/queue.status"
while [ $i -lt ${#jobs[@]} ] || [ ${#busy[@]} -gt 0 ]; do
  for g in $CARDS; do
    [ -n "${busy[$g]:-}" ] && continue
    if taken "$g"; then
      unset "free_since[$g]"
      continue
    fi
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")
    if [ "$used" -lt 1500 ]; then
      now=$(date +%s)
      free_since[$g]=${free_since[$g]:-$now}
      [ $((now - ${free_since[$g]})) -lt 90 ] && continue
    else
      unset "free_since[$g]"
      continue
    fi
    [ $i -lt ${#jobs[@]} ] || continue
    tag=${jobs[$i]%%|*}; rest=${jobs[$i]#*|}
    echo "START $tag gpu$g $(date +%H:%M:%S)" >> "$LOGDIR/queue.status"
    (
      CUDA_VISIBLE_DEVICES=$g $P -u scratch_lm.py --tag "$tag" $rest > "$LOGDIR/$tag.log" 2>&1
      echo "DONE $tag $(date +%H:%M:%S) $(grep -E '^  step' "$LOGDIR/$tag.log" | tail -1 | cut -c1-90)" >> "$LOGDIR/queue.status"
      if [ -n "$VLLM" ] && [ -f "$CKPT/$tag/config.json" ]; then
        CUDA_VISIBLE_DEVICES=$g $VLLM -W ignore scratch_eval.py --model "$CKPT/$tag" --problems "$PROB" \
          --out "$LOGDIR/eval" > "$LOGDIR/eval_$tag.log" 2>&1 \
          && echo "EVAL $tag $(grep '^{' "$LOGDIR/eval_$tag.log" | cut -c1-150 | tr '\n' ' ')" >> "$LOGDIR/queue.status" \
          || echo "EVAL FAILED $tag" >> "$LOGDIR/queue.status"
      fi
    ) &
    busy[$g]=$!
    i=$((i + 1))
    sleep 45          # give it time to claim the card before the loop looks again
  done
  for g in "${!busy[@]}"; do kill -0 "${busy[$g]}" 2>/dev/null || unset "busy[$g]"; done
  sleep 30
done
echo "ALL DONE $(date +%H:%M:%S)" >> "$LOGDIR/queue.status"
