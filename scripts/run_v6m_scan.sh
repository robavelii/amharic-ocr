#!/usr/bin/env bash
# Runs ON the box: continue v6m (best on real scans) the long2 way, with the proclamation
# lines given scan-style damage (blur, low resolution, ink spread, binarising, noise, JPEG)
# so clean rendered text also helps on scanned pages. Scored on the constitution scan lines.
cd /workspace/amharic-ocr && MODEL=v6_medium RUN=v6m_scan FROM=runs/v6m/long/best_accuracy \
  FROM_CFG=configs/gen/rec_v6m_long.yml SCAN=0.8 EPOCHS="${EPOCHS:-5}" MAX_HOURS="${MAX_HOURS:-5}" \
  bash scripts/run_long2.sh  # no exec: queue.sh tracks the wrapper by name
