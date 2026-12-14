#!/usr/bin/env bash
# Runs ON the box after cloning PaddleOCR: local fixes for upstream bugs. Idempotent.
set -euo pipefail
cd /workspace/amharic-ocr/third_party/PaddleOCR

# NumPy 2.x refuses int() on a 1-element array; EastRandomCropData (det training) did that.
sed -i 's/xx = int(np.random.choice(axis, size=1))/xx = int(np.random.choice(axis))/' \
  ppocr/data/imaug/random_crop_data.py
grep -q "xx = int(np.random.choice(axis))" ppocr/data/imaug/random_crop_data.py && echo "patched random_crop_data.py"
