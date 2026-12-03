#!/bin/bash
# Run the jobs in a file as cards come free.
#
#   scripts/gpu_queue.sh JOBS "0 1 2 3 7" LOGDIR [python]
#
# JOBS holds one job a line, "tag|arguments" for scratch_lm.py; blank lines and
# lines starting with # are skipped. A card counts as free when it holds less
# than 1.5GB, so a card that another queue is still evaluating on is left
# alone. Jobs start in the order of the file, one to a card.
JOBS=$1; CARDS=$2; LOGDIR=$3; P=${4:-python3}
cd "$(dirname "$0")/.." || exit 1
mkdir -p "$LOGDIR"
mapfile -t jobs < <(grep -v '^#' "$JOBS" | grep -v '^[:space:]*$')
i=0
declare -A busy
echo "QUEUE START $(date +%H:%M:%S), ${#jobs[@]} jobs, cards $CARDS" >> "$LOGDIR/queue.status"
while [ $i -lt ${#jobs[@]} ] || [ ${#busy[@]} -gt 0 ]; do
  for g in $CARDS; do
    [ -n "${busy[$g]:-}" ] && continue
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")
    [ "$used" -lt 1500 ] || continue
    [ $i -lt ${#jobs[@]} ] || continue
    tag=${jobs[$i]%%|*}; rest=${jobs[$i]#*|}
    echo "START $tag gpu$g $(date +%H:%M:%S)" >> "$LOGDIR/queue.status"
    ( CUDA_VISIBLE_DEVICES=$g $P -u scratch_lm.py --tag "$tag" $rest > "$LOGDIR/$tag.log" 2>&1
      echo "DONE $tag $(date +%H:%M:%S) $(grep -E '^  step' "$LOGDIR/$tag.log" | tail -1 | cut -c1-80)" >> "$LOGDIR/queue.status" ) &
    busy[$g]=$!
    i=$((i + 1))
    sleep 45          # give it time to claim the card before the loop looks again
  done
  for g in "${!busy[@]}"; do kill -0 "${busy[$g]}" 2>/dev/null || unset "busy[$g]"; done
  sleep 30
done
echo "ALL DONE $(date +%H:%M:%S)" >> "$LOGDIR/queue.status"
