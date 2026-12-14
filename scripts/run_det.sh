#!/usr/bin/env bash
# Runs ON the box: page text-detection fine-tune (PP-OCRv5 server det) on synthetic pages.
#   nohup bash scripts/run_det.sh > logs/run_det.log 2>&1 &
# Env: N_PAGES (5000), EPOCHS (60), MAX_HOURS (4: hard time budget for training),
#      PREP_ONLY=1 renders pages only, WORKERS (render workers, 32; 8 while another phase trains)
# No real page test set exists yet: hmean here is on held-out synthetic pages only.
set -euo pipefail
cd /workspace/amharic-ocr
N_PAGES="${N_PAGES:-5000}"; EPOCHS="${EPOCHS:-60}"; MAX_HOURS="${MAX_HOURS:-4}"; RUN=det
W=$PWD; PY=$W/.venv/bin/python; P=$W/out/pages_v1; WORKERS="${WORKERS:-32}"
ts() { date '+%F %T'; }

if pgrep -f "[v]llm serve" >/dev/null; then echo "vLLM is running and holds the GPU; stop it first"; exit 1; fi

if [[ ! -f $P/train.txt ]]; then
  echo "$(ts) rendering $N_PAGES pages"
  $PY synth/render_pages.py --corpus data/text/am_train.txt --fonts data/fonts \
    --dict dict/amharic_dict_v1.txt --out "$P" -n "$N_PAGES" --workers "$WORKERS"
  shuf --random-source=<(yes) "$P/labels.txt" > "$P/all.txt"
  head -n 200 "$P/all.txt" > "$P/val.txt"
  tail -n +201 "$P/all.txt" > "$P/train.txt"
  rm "$P/all.txt"
  wc -l "$P/train.txt" "$P/val.txt"; du -sh "$P"
fi
if [[ "${PREP_ONLY:-0}" == 1 ]]; then echo "$(ts) prep done"; exit 0; fi

mkdir -p configs/gen
$PY scripts/make_det_config.py --data-dir "$P" --train "$P/train.txt" --val "$P/val.txt" \
  --save-dir "$W/runs/$RUN" --epochs "$EPOCHS" --out "configs/gen/$RUN.yml"
cp "configs/gen/$RUN.yml" "logs/$RUN.yml"

echo "$(ts) training $RUN (budget ${MAX_HOURS}h)"
set +e
(cd third_party/PaddleOCR && timeout "${MAX_HOURS}h" $PY tools/train.py -c "$W/configs/gen/$RUN.yml") > "logs/train_$RUN.log" 2>&1
rc=$?
set -e
if [[ $rc -eq 124 ]]; then echo "$(ts) hit the ${MAX_HOURS}h budget; keeping best_accuracy so far"
elif [[ $rc -ne 0 ]]; then echo "$(ts) training failed (exit $rc)"; tail -n 20 "logs/train_$RUN.log"; exit $rc
else echo "$(ts) training finished"; fi
grep "best metric" "logs/train_$RUN.log" | tail -1 || true

echo "$(ts) eval on held-out synthetic pages"
(cd third_party/PaddleOCR && $PY tools/eval.py -c "$W/configs/gen/$RUN.yml" \
  -o Global.checkpoints="$W/runs/$RUN/best_accuracy") 2>&1 | grep -E "precision|recall|hmean" | tail -4
echo "$(ts) done"
