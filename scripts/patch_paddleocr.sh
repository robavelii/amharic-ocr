#!/usr/bin/env bash
# Runs ON the box after cloning PaddleOCR: local fixes for upstream bugs. Idempotent.
set -euo pipefail
cd /workspace/amharic-ocr/third_party/PaddleOCR

# NumPy 2.x refuses int() on a 1-element array; EastRandomCropData (det training) did that.
sed -i 's/xx = int(np.random.choice(axis, size=1))/xx = int(np.random.choice(axis))/' \
  ppocr/data/imaug/random_crop_data.py
grep -q "xx = int(np.random.choice(axis))" ppocr/data/imaug/random_crop_data.py && echo "patched random_crop_data.py"

# Rec backbones pool to a FIXED 40 CTC time steps in training mode (but width/8 at inference).
# Fine at 48x320, impossible for long lines: a 120-char line can't be read in 40 steps.
# Pool to the inference width instead (same 40 steps at 320 px, so short stages are unchanged).
for f in ppocr/modeling/backbones/rec_pphgnetv2.py ppocr/modeling/backbones/rec_hgnet.py \
         ppocr/modeling/backbones/rec_lcnetv3.py \
         ppocr/modeling/backbones/rec_lcnetv4.py; do
  sed -i 's/x = F.adaptive_avg_pool2d(x, \[1, 40\])/x = F.adaptive_avg_pool2d(x, [1, x.shape[3] \/\/ 2])  # amharic-ocr: width\/8 steps/' "$f"
  grep -q "amharic-ocr: width/8 steps" "$f" && echo "patched $(basename "$f")"
done

# Scan-style damage for clean rendered lines (make_rec_config.py --scan-degrade).
cp /workspace/amharic-ocr/paddle_ext/scan_degrade.py ppocr/data/imaug/scan_degrade.py
grep -q "from .scan_degrade import ScanDegrade" ppocr/data/imaug/__init__.py || \
  sed -i 's/^from .operators import \*$/from .operators import *\nfrom .scan_degrade import ScanDegrade  # amharic-ocr/' ppocr/data/imaug/__init__.py
grep -q "from .scan_degrade import ScanDegrade" ppocr/data/imaug/__init__.py && echo "added ScanDegrade"
