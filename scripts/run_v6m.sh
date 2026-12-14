#!/usr/bin/env bash
# Runs ON the box: PP-OCRv6 medium rec (PPLCNetV4 medium; width/8 time steps like v5),
# the second candidate against the v5 server model. See run_rec2.sh.
cd /workspace/amharic-ocr && MODEL=v6_medium RUN=v6m bash scripts/run_rec2.sh  # no exec: queue.sh tracks the wrapper by name
