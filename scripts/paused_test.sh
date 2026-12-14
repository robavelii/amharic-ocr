#!/usr/bin/env bash
# Runs ON the box: pause whatever PaddleOCR training is running, run a short test command
# with a time limit, and ALWAYS resume the training afterwards (even if this script is
# killed or the SSH session drops). Run it detached:
#   nohup bash scripts/paused_test.sh 170 <cmd...> > logs/paused_test.log 2>&1 &
set -uo pipefail
cd /workspace/amharic-ocr
SECS="$1"; shift
P="$(pgrep -f "^/workspace/amharic-ocr/.venv/bin/python tools/train.py" | tr '\n' ' ')"
resume() { [[ -n "$P" ]] && kill -CONT $P 2>/dev/null; echo "$(date '+%T') resumed: ${P:-nothing was paused}"; }
trap resume EXIT INT TERM HUP
[[ -n "$P" ]] && kill -STOP $P && echo "$(date '+%T') paused $(echo $P | wc -w) training processes"
timeout "$SECS" "$@"; rc=$?
echo "$(date '+%T') test exited with $rc"
