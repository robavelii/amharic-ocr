#!/usr/bin/env bash
# Runs ON the box, as the last queue phase: final backups, then stop this instance so it
# stops billing for the GPU (a stopped instance keeps its disk, billed at the storage rate).
# Uses the instance's own key from vast's container environment; nothing is copied off the box.
#   bash scripts/queue.sh ... stop:scripts/run_stop.sh
# Env: RUNS (runs to back up once more), DRY (1: check the key, don't stop),
#      NOBACKUP (1: skip the backups and log upload, e.g. for a quick DRY=1 key check)
# Check it works right after starting a queue: NOBACKUP=1 DRY=1 bash scripts/run_stop.sh
set -uo pipefail
cd "${BOX_DIR:-/workspace/amharic-ocr}"
ts() { date '+%F %T'; }
if [[ ${NOBACKUP:-0} != 1 ]]; then
for r in ${RUNS:-v6m_scan v6m_scan2 mobile_scan server_scan}; do
  [[ -d runs/$r ]] || continue
  echo "$(ts) final backup of $r"; bash scripts/sync_ckpt.sh "$r" 2>&1 | tail -n 1
done
{ echo "stopping the box at $(date -u '+%F %H:%M UTC')"; bash scripts/box_status.sh; } > logs/STATUS.txt 2>&1
.venv/bin/hf upload "${HF_REPO:-robavelii/amharic-ocr}" logs/STATUS.txt STATUS.txt --repo-type model --private \
  --commit-message "final status" >/dev/null 2>&1 && echo "$(ts) published STATUS.txt"
.venv/bin/hf upload "${HF_REPO:-robavelii/amharic-ocr}" logs logs/final --repo-type model --private \
  --include "run_*.log" --include "queue*.log" --include "rec_*.yml" --commit-message "final run logs" >/dev/null 2>&1 \
  && echo "$(ts) uploaded run logs to logs/final/"
fi

# vast puts the instance id and a key scoped to it in PID 1's environment. The REST API is
# called with curl directly: no CLI install at stop time (on 16 Dec a half-made .venv-vast
# made the stop fail silently and the box sat idle until the credit ran out).
envv() { tr '\0' '\n' < /proc/1/environ | sed -n "s/^$1=//p"; }
id="${VAST_ID:-$(envv CONTAINER_ID)}"; key="${VAST_KEY:-$(envv CONTAINER_API_KEY)}"
API="${VAST_API:-https://console.vast.ai/api/v0}"
fail() { echo "$(ts) STOP FAILED: $*: stop the box from the vast console"; exit 1; }
[[ -n $id && -n $key ]] || fail "no CONTAINER_ID/CONTAINER_API_KEY"
status() {  # prints actual_status, or nothing if the key or the call fails
  curl -fsS -m 30 -H "Authorization: Bearer $key" "$API/instances/$id/?owner=me" 2>/dev/null \
    | python3 -c 'import json,sys; print((json.load(sys.stdin).get("instances") or {}).get("actual_status") or "")' 2>/dev/null
}
st="$(status)"
[[ -n $st ]] || fail "key check failed for instance $id"
echo "$(ts) instance $id is $st"
if [[ ${DRY:-0} == 1 ]]; then echo "$(ts) DRY=1: key works, not stopping"; echo "$(ts) done"; exit 0; fi
sync
for try in 1 2 3; do
  out="$(curl -fsS -m 30 -X PUT -H "Authorization: Bearer $key" -H "Content-Type: application/json" \
           -d '{"state": "stopped"}' "$API/instances/$id/" 2>&1)"
  if [[ $out == *'"success": true'* || $out == *'"success":true'* ]]; then
    echo "$(ts) stop requested (try $try)"
    echo "$(ts) done"  # the queue checks for this; the stop may end this process any moment
    exit 0
  fi
  echo "$(ts) stop try $try failed: ${out:0:200}"; sleep 30
done
fail "the stop API refused 3 times"
