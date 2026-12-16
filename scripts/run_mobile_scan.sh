#!/usr/bin/env bash
# Runs ON the box: the mobile model (phones, CPU-only installs) trained the long2 way with
# scan-damaged proclamation lines, from mobile/long. See run_v6m_scan.sh.
cd /workspace/amharic-ocr && MODEL=mobile RUN=mobile_scan FROM=runs/mobile/long/best_accuracy \
  FROM_CFG=configs/gen/rec_mobile_long.yml SCAN=0.8 EPOCHS="${EPOCHS:-3}" MAX_HOURS="${MAX_HOURS:-3.5}" \
  bash scripts/run_long2.sh  # no exec: queue.sh tracks the wrapper by name
