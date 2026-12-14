#!/usr/bin/env bash
# Runs ON the box: chain phases so the GPU never sits idle between them.
#   nohup bash scripts/queue.sh s1:none long:scripts/run_long.sh > logs/queue.log 2>&1 &
#
# Each item is <run>:<script>. "none" means the phase is already running: the queue
# just waits for it. A phase is finished when logs/run_<run>.log ends with "done".
# If a runner exits without that, the queue logs "FAILED" and moves on to the next phase
# (an idle GPU costs more than a wasted attempt; runners exit at once if their inputs are
# missing). scripts/box_status.sh surfaces FAILED lines as alerts.
# Every phase gets an hourly HF checkpoint sync while it runs.
set -uo pipefail
cd /workspace/amharic-ocr
ts() { date '+%F %T'; }

finished() { tail -n 1 "logs/run_$1.log" 2>/dev/null | grep -q " done$"; }
running()  { pgrep -f "^bash scripts/run_$1.sh" >/dev/null; }  # anchored: the queue's own args name the scripts

for item in "$@"; do
  run="${item%%:*}"; script="${item#*:}"
  if [[ "$script" != none ]]; then
    echo "$(ts) starting $run ($script)"
    nohup bash "$script" > "logs/run_$run.log" 2>&1 < /dev/null &
    sleep 5
    pgrep -f "[s]ync_ckpt.sh $run " >/dev/null || \
      nohup bash scripts/sync_ckpt.sh "$run" --every 60 > "logs/sync_$run.log" 2>&1 < /dev/null &
  fi
  echo "$(ts) waiting for $run"
  while running "$run"; do sleep 60; done
  if finished "$run"; then
    echo "$(ts) $run finished"
  else
    echo "$(ts) $run FAILED (no 'done' in logs/run_$run.log); continuing with the next phase. Last lines:"
    tail -n 5 "logs/run_$run.log" | sed 's/^/    /'
  fi
done
echo "$(ts) queue empty: nothing left to run, the GPU is idle from here"
