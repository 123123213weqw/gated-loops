#!/bin/bash
# Relay experiment logs from the L40 host to the status-page host. The two hosts
# cannot reach each other, so this Mac is the bridge. Runs until both queues in
# $SRC report ALL DONE, resyncing every minute.
SRC=${SRC:-/data/wangyue/runs/retrofit9}
LOCAL=${LOCAL:-/tmp/loopsync/retrofit9}
mkdir -p "$LOCAL"
while true; do
  rsync -a --exclude '*.pt' WZU_L40_Jump:"$SRC"/ "$LOCAL"/ >>/tmp/loopgate_relay.log 2>&1
  rsync -a "$LOCAL"/ Star_4090D_TS:"$SRC"/ >>/tmp/loopgate_relay.log 2>&1
  if ssh -o ConnectTimeout=10 -n WZU_L40_Jump \
      "grep -q 'ALL DONE' $SRC/queue.status && grep -q 'ALL DONE' $SRC/queue33.status" \
      2>/dev/null; then
    echo "relay finished $(date)" >>/tmp/loopgate_relay.log
    break
  fi
  sleep 60
done
