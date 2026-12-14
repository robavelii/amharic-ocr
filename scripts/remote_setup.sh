#!/usr/bin/env bash
# Runs ON the GPU box: Python 3.12 venv with PaddlePaddle GPU + PaddleOCR source.
# The vllm image ships Python 3.14, which PaddlePaddle has no wheels for.
#   bash scripts/remote_setup.sh
set -euo pipefail
cd /workspace/amharic-ocr
PADDLE_VER="${PADDLE_VER:-3.4.0}"
PADDLE_CU="${PADDLE_CU:-cu129}"
PADDLEOCR_REF="${PADDLEOCR_REF:-main}"

[[ -d .venv ]] || uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install "paddlepaddle-gpu==$PADDLE_VER" \
  --index-url "https://www.paddlepaddle.org.cn/packages/stable/$PADDLE_CU/" \
  --extra-index-url https://pypi.org/simple
uv pip install fonttools pillow numpy pyyaml rapidfuzz huggingface_hub datasets pyarrow

if [[ ! -d third_party/PaddleOCR ]]; then
  git clone --depth 1 --branch "$PADDLEOCR_REF" https://github.com/PaddlePaddle/PaddleOCR third_party/PaddleOCR
fi
uv pip install -r third_party/PaddleOCR/requirements.txt
git -C third_party/PaddleOCR rev-parse --short HEAD > third_party/PaddleOCR.rev
bash scripts/patch_paddleocr.sh

python - <<'EOF'
import paddle
paddle.utils.run_check()
print("paddle", paddle.__version__, "cuda", paddle.version.cuda(), "gpus", paddle.device.cuda.device_count())
EOF
