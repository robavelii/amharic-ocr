#!/usr/bin/env bash
# Runs ON the box, as the last queue phase: final backups, then stop this instance so it
# stops billing for the GPU (a stopped instance keeps its disk, billed at the storage rate).
# Uses the instance's own key from vast's container environment; nothing is copied off the box.
#   bash scripts/queue.sh ... stop:scripts/run_stop.sh
# Env: RUNS (runs to back up once more; default v6m_scan), DRY (1: check the key, don't stop)
set -uo pipefail
cd /workspace/amharic-ocr
ts() { date '+%F %T'; }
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

# vast puts the instance id and a key scoped to it in PID 1's environment
envv() { tr '\0' '\n' < /proc/1/environ | sed -n "s/^$1=//p"; }
id="$(envv CONTAINER_ID)"; key="$(envv CONTAINER_API_KEY)"
[[ -n $id && -n $key ]] || { echo "$(ts) no CONTAINER_ID/CONTAINER_API_KEY: stop the box from the vast console"; exit 1; }
VA=.venv-vast/bin/vastai
[[ -x $VA ]] || { uv venv -q .venv-vast && VIRTUAL_ENV=$PWD/.venv-vast uv pip install -q vastai; }
st="$($VA show instance "$id" --api-key "$key" --raw 2>/dev/null | .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin).get("actual_status"))' 2>/dev/null)"
echo "$(ts) instance $id is ${st:-unknown (key check failed)}"
if [[ ${DRY:-0} == 1 ]]; then echo "$(ts) DRY=1: not stopping"; echo "$(ts) done"; exit 0; fi
echo "$(ts) done"  # written first: the stop ends this process
sync
$VA stop instance "$id" --api-key "$key"
