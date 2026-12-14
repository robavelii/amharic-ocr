#!/usr/bin/env bash
# Runs ON the box, independent of the queue and of your laptop: every EVERY minutes
# (default 30), write the queue status to logs/STATUS.txt and publish it as STATUS.txt
# in the private HF repo, so it can be read from a phone:
#   https://huggingface.co/<repo>/blob/main/STATUS.txt
#   nohup bash scripts/heartbeat.sh > logs/heartbeat.log 2>&1 &
cd /workspace/amharic-ocr
EVERY="${EVERY:-30}"; HF=.venv/bin/hf; REPO="${HF_REPO:-robavelii/amharic-ocr}"
while true; do
  { echo "updated every ${EVERY} min by scripts/heartbeat.sh on the training box"; echo
    bash scripts/box_status.sh; } > logs/STATUS.txt 2>&1
  $HF upload "$REPO" logs/STATUS.txt STATUS.txt --repo-type model --private \
    --commit-message "status $(date -u '+%F %H:%M UTC')" >/dev/null 2>&1 \
    && echo "$(date '+%F %T') published STATUS.txt" || echo "$(date '+%F %T') publish failed"
  sleep $((EVERY * 60))
done
