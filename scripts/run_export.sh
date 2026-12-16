#!/usr/bin/env bash
# Runs ON the box (CPU only): export trained models for deployment and check the exports.
#   nohup bash scripts/run_export.sh > logs/run_export.log 2>&1 &
# For det and every rec model that exists (long2 or long, mobile, v6m, and the *_scan runs):
#   1. tools/export_model.py -> export/<name>/ (Paddle inference model, CTC branch only)
#   2. paddle2onnx            -> export/<name>.onnx for rec models (the plan's ONNX Runtime path)
#   3. read N validation lines with the exported Paddle model and with ONNX Runtime;
#      both CERs are printed, and should match each other and the training-side eval
#   det: recall/precision of the exported model on N synthetic val pages
# Uses its own venv (.venv-export, CPU Paddle of the same version) so nothing changes under
# a training job. Env: N (300 lines), UPLOAD (1: upload export/ to the private HF repo)
set -euo pipefail
cd /workspace/amharic-ocr
N="${N:-300}"; W=$PWD; X=$W/.venv-export; PY=$X/bin/python; P=third_party/PaddleOCR
ts() { date '+%F %T'; }
export CUDA_VISIBLE_DEVICES=""

if [[ ! -x $PY ]]; then
  echo "$(ts) creating .venv-export"
  uv venv --python 3.12 "$X" >/dev/null
  VIRTUAL_ENV=$X uv pip install -q "paddlepaddle==3.4.0" paddle2onnx onnxruntime rapidfuzz \
    --index-url https://www.paddlepaddle.org.cn/packages/stable/cpu/ --extra-index-url https://pypi.org/simple \
    -r $P/requirements.txt
fi
mkdir -p export

# name : config : checkpoint
main=long2; [[ -f runs/long2/best_accuracy.pdparams ]] || main=long
models=("det:configs/gen/det.yml:runs/det/best_accuracy"
        "rec_server:configs/gen/rec_$main.yml:runs/$main/best_accuracy"
        "rec_mobile:configs/gen/rec_mobile_long.yml:runs/mobile/long/best_accuracy"
        "rec_v6m:configs/gen/rec_v6m_long.yml:runs/v6m/long/best_accuracy"
        "rec_v6m_scan:configs/gen/rec_v6m_scan.yml:runs/v6m_scan/best_accuracy"
        "rec_v6m_scan2:configs/gen/rec_v6m_scan2.yml:runs/v6m_scan2/best_accuracy"
        "rec_mobile_scan:configs/gen/rec_mobile_scan.yml:runs/mobile_scan/best_accuracy"
        "rec_server_scan:configs/gen/rec_server_scan.yml:runs/server_scan/best_accuracy")

# validation lines for the read check (cleaned Fidel val + long synthetic val)
shuf -n "$N" --random-source=<(yes) logs/val_long.txt > logs/export_check.txt

for item in "${models[@]}"; do
  IFS=: read -r name cfg ck <<< "$item"
  [[ -f $cfg && -f $ck.pdparams ]] || { echo "$(ts) skip $name (no $ck.pdparams)"; continue; }
  echo "$(ts) export $name from $ck"
  rm -rf "export/$name" "export/$name.onnx"
  if ! (cd $P && $PY tools/export_model.py -c "$W/$cfg" \
          -o Global.pretrained_model="$W/$ck" Global.save_inference_dir="$W/export/$name") \
          > "logs/export_$name.log" 2>&1; then
    echo "  export failed:"; tail -n 8 "logs/export_$name.log"; continue
  fi
  mf="$(cd "export/$name" && ls inference.json inference.pdmodel 2>/dev/null | head -1 || true)"
  if [[ -z $mf ]]; then echo "  no model file in export/$name:"; ls "export/$name"; continue; fi
  # opset 17: native LayerNormalization. At 14 it's split into mean/sqrt ops and the mobile
  # model's large activations make the variance negative (NaN output).
  if [[ $name == det ]]; then
    echo "  onnx: skipped (paddle2onnx 2.1 can't convert this det model; use export/det with Paddle Inference)"
  elif $X/bin/paddle2onnx --model_dir "export/$name" --model_filename "$mf" --params_filename inference.pdiparams \
       --save_file "export/$name.onnx" --opset_version 17 >> "logs/export_$name.log" 2>&1; then
    echo "  onnx: export/$name.onnx ($(du -h "export/$name.onnx" | cut -f1))"
  else
    echo "  paddle2onnx failed:"; tail -n 8 "logs/export_$name.log"
  fi
  kind=rec; [[ $name == det ]] && kind=det
  nice $PY scripts/check_export.py $kind --model "export/$name" 2>&1 | grep -E "CER|recall|Error|error" || true
  [[ -f export/$name.onnx ]] && { nice $PY scripts/check_export.py $kind --model "export/$name" --onnx 2>&1 \
                                    | grep -E "CER|recall|Error|error" || true; }
done

du -sh export
# back up to the private HF repo (export/ is not in git)
if [[ ${UPLOAD:-1} == 1 ]]; then
  $W/.venv/bin/hf upload "${HF_REPO:-robavelii/amharic-ocr}" export export --repo-type model --private \
    --commit-message "exported models $(date -u '+%F %H:%M UTC')" >/dev/null 2>&1 \
    && echo "$(ts) uploaded export/ to https://huggingface.co/${HF_REPO:-robavelii/amharic-ocr}/tree/main/export" \
    || echo "$(ts) HF upload of export/ failed (models are still on the box under export/)"
fi
echo "$(ts) done"
