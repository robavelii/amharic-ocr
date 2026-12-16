#!/usr/bin/env bash
# Runs ON the box: continue the long-stage server model, aimed at the plan's v1 targets
# (Fidel typed under 3% CER, handwritten under 15%). Handwriting is the weakest type, so
# its lines are sampled 3x per epoch (the list appears three times); long synthetic lines
# are halved. Lines from born-digital federal proclamations (real gazette layout and fonts,
# scripts/pdf_lines.py; Unicode and glyph-recovered sets) are added once if present. Half the
# long stage's learning rate.
# Ends with before/after Fidel and proclamation test scores and the most frequent character
# confusions (the plan's error review).
#   nohup bash scripts/run_long2.sh > logs/run_long2.log 2>&1 &
# Also scores the constitution scan lines (data/real/constitution) before and after.
# Env: EPOCHS (5), MAX_HOURS (6, hard budget), LR (1e-4), BS (32; halved on GPU OOM),
#      FROM (runs/long/best_accuracy), FROM_CFG (its config, configs/gen/rec_long.yml),
#      MODEL (server; must match FROM), RUN (long2),
#      SCAN (0; probability of scan-style damage on proclamation lines, paddle_ext/scan_degrade.py)
set -euo pipefail
cd /workspace/amharic-ocr
EPOCHS="${EPOCHS:-5}"; MAX_HOURS="${MAX_HOURS:-6}"; LR="${LR:-1e-4}"; BS="${BS:-32}"
FROM="${FROM:-runs/long/best_accuracy}"; RUN="${RUN:-long2}"
FROM_CFG="${FROM_CFG:-configs/gen/rec_long.yml}"; MODEL="${MODEL:-server}"; SCAN="${SCAN:-0}"
W=$PWD; PY=$W/.venv/bin/python; F=data/fidel/paddle
ts() { date '+%F %T'; }

if [[ $SCAN != 0 ]] && ! grep -q ScanDegrade third_party/PaddleOCR/ppocr/data/imaug/__init__.py; then
  echo "SCAN=$SCAN but PaddleOCR lacks ScanDegrade: run scripts/patch_paddleocr.sh"; exit 1
fi
if pgrep -f "[v]llm serve" >/dev/null; then echo "vLLM is running and holds the GPU; stop it first"; exit 1; fi
for f in "$FROM.pdparams" $F/train_crop_wh.txt out/synth_long/train_wh.txt out/synth_v1/train_rel_wh.txt \
         logs/val_long.txt "$FROM_CFG"; do
  [[ -f $f ]] || { echo "missing $f: run the long phase first"; exit 1; }
done

# handwritten subset of the (cropped, cleaned, size-filtered) Fidel list
$PY - <<'EOF'
import csv
from pathlib import Path
typ = {Path(r["image_filename"]).stem: r["type"] for r in csv.DictReader(open("data/fidel/train_labels.csv", encoding="utf-8"))}
src = "data/fidel/paddle/train_crop_wh.txt"
hand = [l for l in open(src, encoding="utf-8") if typ.get(Path(l.split("\t", 1)[0]).stem) == "handwritten"]
Path("data/fidel/paddle/train_crop_hand_wh.txt").write_text("".join(hand), encoding="utf-8")
print(f"handwritten lines: {len(hand)}")
EOF

# proclamation lines (optional: training goes ahead without them): Unicode text layers, and
# those recovered by glyph shape (scripts/glyph_map.py, pdf_lines.py --mode legacy)
SETS=(data/real/proclamations data/real/proclamations_vg)
EXTRA=(); EXTRA_RATIO=()
for P in "${SETS[@]}"; do
  if [[ -s $P/train/lines.txt ]] && $PY scripts/add_wh.py --data-dir "$W" $P/train/lines.txt && [[ -s $P/train/lines_wh.txt ]]; then
    EXTRA+=("$W/$P/train/lines_wh.txt"); EXTRA_RATIO+=(1.0)
    echo "$(ts) $P lines: $(wc -l < $P/train/lines_wh.txt)"
  else
    echo "$(ts) no $P lines; training without them"
  fi
done

make_config() {
  # Fidel all types x1 + handwritten x2 more = handwriting x3; long synthetic x0.5; short x0.5;
  # each proclamation set x1
  $PY scripts/make_rec_config.py --model "$MODEL" --stage long --data-dir "$W" --scan-degrade "$SCAN" \
    --train "$W/$F/train_crop_wh.txt" "$W/$F/train_crop_hand_wh.txt" "$W/$F/train_crop_hand_wh.txt" \
            "$W/out/synth_long/train_wh.txt" "$W/out/synth_v1/train_rel_wh.txt" "${EXTRA[@]}" \
    --ratio 1.0 1.0 1.0 0.5 0.5 "${EXTRA_RATIO[@]}" --ds-width --val "$W/logs/val_long.txt" --bs "$1" --lr "$LR" \
    --checkpoint "$W/$FROM" --save-dir "$W/runs/$RUN" --epochs "$EPOCHS" --eval-every 3000 \
    --out "configs/gen/rec_$RUN.yml"
  cp "configs/gen/rec_$RUN.yml" "logs/rec_$RUN.yml"
}
train() {
  echo "$(ts) training $RUN (batch $BS, lr $LR, budget ${MAX_HOURS}h)"
  set +e
  # per-epoch optimizer states are 2x the weights and only latest.pdopt is ever resumed from;
  # drop them as they appear (the box's disk is nearly full)
  ( while sleep 120; do rm -f "runs/$RUN"/iter_epoch_*.pdopt; done ) & pruner=$!
  (cd third_party/PaddleOCR && timeout "${MAX_HOURS}h" $PY tools/train.py -c "$W/configs/gen/rec_$RUN.yml") \
    > "logs/train_$RUN.log" 2>&1
  rc=$?
  kill $pruner 2>/dev/null; rm -f "runs/$RUN"/iter_epoch_*.pdopt
  set -e
}

make_config "$BS"
train
if [[ $rc -ne 0 && $rc -ne 124 ]] && grep -q "ResourceExhaustedError\|Out of memory" "logs/train_$RUN.log"; then
  BS=$((BS / 2)); echo "$(ts) GPU out of memory; retrying with batch $BS"
  mv "logs/train_$RUN.log" "logs/train_${RUN}_oom.log"; rm -rf "runs/$RUN"
  make_config "$BS"
  train
fi
if [[ $rc -eq 124 ]]; then echo "$(ts) hit the ${MAX_HOURS}h budget; keeping what was saved"
elif [[ $rc -ne 0 ]]; then echo "$(ts) training failed (exit $rc)"; tail -n 20 "logs/train_$RUN.log"; exit $rc; fi
echo "$(ts) training finished"
grep "best metric" "logs/train_$RUN.log" | tail -1 || true

echo "$(ts) picking the best checkpoint at native width"
bash scripts/pick_best.sh "configs/gen/rec_$RUN.yml" "runs/$RUN" "logs/val_long.txt"

# before (long) and after, on the cleaned cropped test and on raw Fidel test images
for mc in "$FROM:$FROM_CFG:$(dirname "$FROM")/eval_fidel_clean.tsv" \
          "runs/$RUN/best_accuracy:configs/gen/rec_$RUN.yml:runs/$RUN/eval_fidel.tsv"; do
  IFS=: read -r m cfg tsv <<< "$mc"
  for imgs in data/fidel/test_crop data/fidel/test; do
    echo "$(ts) Fidel test: $m on $imgs"
    out=""; [[ $imgs == data/fidel/test_crop ]] && out="--out $tsv"
    $PY scripts/eval_rec.py -c "$cfg" --model "$m" \
      --fidel data/fidel/test_labels.csv --images "$imgs" --types typed handwritten synthetic $out 2>&1 \
      | grep -vE "^[IW][0-9]{4}|ppocr INFO|encryption" || true
  done
done

for P in "${SETS[@]}" data/real/constitution; do
  [[ -s $P/test/lines.txt ]] || continue
  for mc in "$FROM:$FROM_CFG" "runs/$RUN/best_accuracy:configs/gen/rec_$RUN.yml"; do
    IFS=: read -r m cfg <<< "$mc"
    echo "$(ts) $P test: $m"
    $PY scripts/eval_rec.py -c "$cfg" --model "$m" --labels $P/test/lines.txt --images . 2>&1 \
      | grep -vE "^[IW][0-9]{4}|ppocr INFO|encryption" || true
  done
done

echo "$(ts) error review ($RUN, cropped test)"
for t in handwritten typed; do
  $PY scripts/confusions.py "runs/$RUN/eval_fidel.tsv" --type "$t" --top 15 || true
done
echo "$(ts) done"
