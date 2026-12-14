#!/usr/bin/env bash
# Runs ON the box: PP-OCRv5 mobile rec (small, for CPU-only installs). See run_rec2.sh.
# Mobile measured ~430 lines/s on s1 (CPU-augmentation bound).
cd /workspace/amharic-ocr && MODEL=mobile RUN=mobile bash scripts/run_rec2.sh  # no exec: queue.sh tracks the wrapper by name
