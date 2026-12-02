#!/bin/bash
# Relay experiment logs from the L40 host to the status-page host. The two hosts
# cannot reach each other, so this Mac is the bridge. Runs until every queue
# named in $QUEUES reports ALL DONE, resyncing every minute.
#
#   SRC=/data/wangyue/runs/retrofit10 LOCAL=/tmp/loopsync/retrofit10 \
#     QUEUES=queue34.status scripts/relay_runs.sh
SRC=${SRC:-/data/wangyue/runs/retrofit9}
LOCAL=${LOCAL:-/tmp/loopsync/retrofit9}
QUEUES=${QUEUES:-queue.status queue33.status}
# space-separated rsync patterns: things too big or too dull for the status page
EXCLUDE=${EXCLUDE:-ckpt/}
ex=()
for e in $EXCLUDE; do ex+=(--exclude "$e"); done
mkdir -p "$LOCAL"
check=""
for q in $QUEUES; do
  check="$check grep -q 'ALL DONE' $SRC/$q &&"
done
check=${check% &&}
while true; do
  rsync -a --exclude '*.pt' "${ex[@]}" WZU_L40_Jump:"$SRC"/ "$LOCAL"/ >>/tmp/loopgate_relay.log 2>&1
  rsync -a --exclude '*.pt' "${ex[@]}" "$LOCAL"/ Star_4090D_TS:"$SRC"/ >>/tmp/loopgate_relay.log 2>&1
  if ssh -o ConnectTimeout=10 -n WZU_L40_Jump "$check" 2>/dev/null; then
    echo "relay finished $(date) ($SRC)" >>/tmp/loopgate_relay.log
    break
  fi
  sleep 60
done
