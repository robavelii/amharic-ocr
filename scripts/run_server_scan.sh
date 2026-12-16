#!/usr/bin/env bash
# Runs ON the box: the server model continued from long2 with scan-damaged proclamation lines
# (long2 itself got worse on the constitution scans). See run_v6m_scan.sh.
cd /workspace/amharic-ocr && MODEL=server RUN=server_scan FROM=runs/long2/best_accuracy \
  FROM_CFG=configs/gen/rec_long2.yml SCAN=0.8 EPOCHS="${EPOCHS:-4}" MAX_HOURS="${MAX_HOURS:-3}" \
  bash scripts/run_long2.sh  # no exec: queue.sh tracks the wrapper by name
