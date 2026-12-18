#!/usr/bin/env bash
# Runs ON the box: safety net for the credit. At the given time, stop the box (with the final
# backups of scripts/run_stop.sh) even if the queue is still running.
#   nohup bash scripts/stop_at.sh "2026-12-17 02:30 UTC" > logs/stop_at.log 2>&1 &
cd /workspace/amharic-ocr
at="$(date -d "$1" +%s)" || exit 1
echo "$(date '+%F %T') will stop the box at $1 unless it has stopped by then"
# check now, not at the deadline, that the stop will work
if ! check="$(NOBACKUP=1 DRY=1 bash scripts/run_stop.sh)"; then
  echo "$check"; echo "$(date '+%F %T') WARNING: the stop check failed; this watchdog cannot stop the box"
else
  echo "$check" | grep -v " done$"
fi
while [[ $(date +%s) -lt $at ]]; do sleep 60; done
echo "$(date '+%F %T') deadline reached: stopping"
pkill -f "^bash scripts/[q]ueue.sh"
exec bash scripts/run_stop.sh
