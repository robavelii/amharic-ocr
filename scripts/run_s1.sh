#!/usr/bin/env bash
# Runs ON the box: stage 1 end to end (render -> split -> train -> Fidel typed eval).
#   nohup bash scripts/run_s1.sh > logs/run_s1.log 2>&1 &
# Env: N (lines, 2000000), EPOCHS (8), RUN (s1), SYNTH (synth_v1)
set -euo pipefail
cd /workspace/amharic-ocr
N="${N:-2000000}"; EPOCHS="${EPOCHS:-8}"; RUN="${RUN:-s1}"; SYNTH="${SYNTH:-synth_v1}"
W=$PWD; S=$W/out/$SYNTH; PY=$W/.venv/bin/python
ts() { date '+%F %T'; }

if pgrep -f "vllm serve" >/dev/null; then echo "vLLM is running and holds the GPU; stop it first"; exit 1; fi

if [[ ! -f $S/train.txt ]]; then
  echo "$(ts) rendering $N lines into $S"
  $PY synth/render_lines.py --corpus data/text/am_train.txt --fonts data/fonts \
    --dict dict/amharic_dict_v1.txt --out "$S" -n "$N" --workers 64 --max-len 25
  shuf --random-source=<(yes) "$S/labels.txt" > "$S/all.txt"
  head -n 3000 "$S/all.txt" > "$S/val.txt"
  tail -n +3001 "$S/all.txt" > "$S/train.txt"
  rm "$S/all.txt"
  wc -l "$S/train.txt" "$S/val.txt"; du -sh "$S"; df -h / | tail -1
fi

mkdir -p configs/gen
$PY scripts/make_rec_config.py --stage s1 --data-dir "$S" --train "$S/train.txt" --val "$S/val.txt" \
  --save-dir "$W/runs/$RUN" --epochs "$EPOCHS" --eval-every 5000 --out "configs/gen/rec_$RUN.yml"
cp "configs/gen/rec_$RUN.yml" "logs/rec_$RUN.yml"

echo "$(ts) training $RUN"
(cd third_party/PaddleOCR && $PY tools/train.py -c "$W/configs/gen/rec_$RUN.yml") > "logs/train_$RUN.log" 2>&1
echo "$(ts) training finished"
grep "best metric" "logs/train_$RUN.log" | tail -1

echo "$(ts) Fidel typed eval"
$PY scripts/eval_rec.py -c "configs/gen/rec_$RUN.yml" --model "runs/$RUN/best_accuracy" \
  --fidel data/fidel/test_labels.csv --images data/fidel/test --types typed handwritten \
  --out "runs/$RUN/eval_fidel.tsv" 2>&1 | grep -vE "^[IW][0-9]{4}|ppocr INFO|encryption"
echo "$(ts) done"
