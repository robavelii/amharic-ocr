#!/usr/bin/env bash
# Runs ON the box: pause whatever PaddleOCR training is running, run a short test command
# with a time limit, and ALWAYS resume the training afterwards (even if this script is
# killed or the SSH session drops). Run it detached:
#   nohup bash scripts/paused_test.sh 170 <cmd...> > logs/paused_test.log 2>&1 &
# The test runs in its own process group and the WHOLE group is killed at the limit
# (TERM, then KILL): plain `timeout bash -c "... python ..."` only killed the bash and
# left the python training on the GPU for hours.
set -uo pipefail
cd /workspace/amharic-ocr
SECS="$1"; shift
P="$(pgrep -f "^/workspace/amharic-ocr/.venv/bin/python tools/train.py" | tr '\n' ' ')"
T=""
cleanup() {
  if [[ -n $T ]] && kill -0 -- "-$T" 2>/dev/null; then
    kill -TERM -- "-$T" 2>/dev/null; sleep 10; kill -KILL -- "-$T" 2>/dev/null
  fi
  [[ -n "$P" ]] && kill -CONT $P 2>/dev/null
  echo "$(date '+%T') resumed: ${P:-nothing was paused}"
}
trap cleanup EXIT INT TERM HUP
[[ -n "$P" ]] && kill -STOP $P && echo "$(date '+%T') paused $(echo $P | wc -w) training processes"

setsid "$@" &   # new session = new process group whose id is the test's pid
T=$!
setsid bash -c "sleep $SECS; kill -TERM -- -$T 2>/dev/null; sleep 10; kill -KILL -- -$T 2>/dev/null" &
W=$!
wait "$T"; rc=$?
kill -- "-$W" 2>/dev/null
echo "$(date '+%T') test exited with $rc"
