#!/usr/bin/env bash
# Runs ON the box: train another rec model the same two ways as the server model:
# short lines (48x320), then long lines (48x1920). Reuses the data the s1 and long
# phases prepared; run those first. Called by thin wrappers (run_mobile.sh, run_v6m.sh).
#   MODEL=mobile RUN=mobile bash scripts/run_rec2.sh
# Env: EPOCHS_S1 (3, each samples half of the 2M s1 lines), EPOCHS_LONG (3),
#      HOURS_S1 (2), HOURS_LONG (3): hard time budgets. Mobile measured ~430 lines/s on s1.
set -euo pipefail
cd /workspace/amharic-ocr
EPOCHS_S1="${EPOCHS_S1:-3}"; EPOCHS_LONG="${EPOCHS_LONG:-3}"
HOURS_S1="${HOURS_S1:-2}"; HOURS_LONG="${HOURS_LONG:-3}"
MODEL="${MODEL:?mobile or v6_medium}"; RUN="${RUN:?run name}"
W=$PWD; PY=$W/.venv/bin/python; R=runs/$RUN
ts() { date '+%F %T'; }

if pgrep -f "[v]llm serve" >/dev/null; then echo "vLLM is running and holds the GPU; stop it first"; exit 1; fi
for f in out/synth_v1/train.txt out/synth_v1/val.txt data/fidel/paddle/train_crop_wh.txt out/synth_long/train_wh.txt \
         out/synth_v1/train_rel_wh.txt logs/val_long.txt; do
  [[ -f $f ]] || { echo "missing $f: run the s1 and long phases first"; exit 1; }
done
mkdir -p configs/gen $R

train() {  # name hours
  echo "$(ts) training $RUN $1 (budget ${2}h)"
  set +e
  (cd third_party/PaddleOCR && timeout "${2}h" $PY tools/train.py -c "$W/configs/gen/rec_${RUN}_$1.yml") \
    > "logs/train_${RUN}_$1.log" 2>&1
  local rc=$?
  set -e
  if [[ $rc -eq 124 ]]; then echo "$(ts) hit the ${2}h budget; keeping best so far"
  elif [[ $rc -ne 0 ]]; then echo "$(ts) $RUN $1 failed (exit $rc)"; tail -n 20 "logs/train_${RUN}_$1.log"; exit $rc; fi
  grep "best metric" "logs/train_${RUN}_$1.log" | tail -1 || true
}

S=$W/out/synth_v1
$PY scripts/make_rec_config.py --model "$MODEL" --stage s1 --data-dir "$S" --train "$S/train.txt" --ratio 0.5 \
  --val "$S/val.txt" --save-dir "$W/$R/s1" --epochs "$EPOCHS_S1" --eval-every 5000 \
  --out configs/gen/rec_${RUN}_s1.yml
cp configs/gen/rec_${RUN}_s1.yml logs/
train s1 "$HOURS_S1"

$PY scripts/make_rec_config.py --model "$MODEL" --stage long --data-dir "$W" \
  --train "$W/data/fidel/paddle/train_crop_wh.txt" "$W/out/synth_long/train_wh.txt" "$W/out/synth_v1/train_rel_wh.txt" \
  --ratio 1.0 1.0 1.0 --ds-width --val "$W/logs/val_long.txt" --checkpoint "$W/$R/s1/best_accuracy" \
  --save-dir "$W/$R/long" --epochs "$EPOCHS_LONG" --eval-every 3000 --out configs/gen/rec_${RUN}_long.yml
cp configs/gen/rec_${RUN}_long.yml logs/
train long "$HOURS_LONG"
bash scripts/pick_best.sh "configs/gen/rec_${RUN}_long.yml" "$R/long" "logs/val_long.txt"

for imgs in data/fidel/test_crop data/fidel/test; do
  echo "$(ts) Fidel test eval ($RUN) on $imgs"
  out=""; [[ $imgs == data/fidel/test_crop ]] && out="--out $R/eval_fidel.tsv"
  $PY scripts/eval_rec.py -c configs/gen/rec_${RUN}_long.yml --model "$R/long/best_accuracy" \
    --fidel data/fidel/test_labels.csv --images "$imgs" --types typed handwritten synthetic $out 2>&1 \
    | grep -vE "^[IW][0-9]{4}|ppocr INFO|encryption" || true
done
echo "$(ts) done"
