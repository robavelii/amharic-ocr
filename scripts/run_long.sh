#!/usr/bin/env bash
# Runs ON the box: long-line stage (48x1920, labels up to 120 chars), continuing from s1.
# Data mix per epoch: Fidel train (typed + handwritten + synthetic), long synthetic
# lines, and a slice of the short s1 lines so short-line accuracy isn't forgotten.
#   nohup bash scripts/run_long.sh > logs/run_long.log 2>&1 &
# Env: N_LONG (400000), EPOCHS (5), FROM (runs/s1/best_accuracy), RUN (long),
#      PREP_ONLY=1 renders data only (run it on spare CPU while the previous phase trains),
#      WORKERS (64; use 8 while another phase trains: the container gets 32 effective cores)
set -euo pipefail
cd /workspace/amharic-ocr
N_LONG="${N_LONG:-400000}"; EPOCHS="${EPOCHS:-5}"; RUN="${RUN:-long}"
FROM="${FROM:-runs/s1/best_accuracy}"
W=$PWD; PY=$W/.venv/bin/python; L=out/synth_long; WORKERS="${WORKERS:-64}"
ts() { date '+%F %T'; }

if pgrep -f "[v]llm serve" >/dev/null; then echo "vLLM is running and holds the GPU; stop it first"; exit 1; fi
# 1. Fidel train labels (fetch_data.sh fidel must have finished)
if [[ ! -f data/fidel/paddle/train.txt ]]; then
  if [[ ! -d data/fidel/train ]]; then
    [[ "${PREP_ONLY:-0}" == 1 ]] && echo "Fidel train not unpacked yet; skipping labels in prep" \
      || { echo "Fidel train not unpacked; run scripts/fetch_data.sh fidel"; exit 1; }
  else
  $PY scripts/fidel_to_paddle.py --csv data/fidel/train_labels.csv --images data/fidel/train \
    --out data/fidel/paddle --val 2000
  fi
fi

# 2. long synthetic lines
if [[ ! -f $L/train.txt ]]; then
  echo "$(ts) rendering $N_LONG long lines"
  $PY synth/render_lines.py --corpus data/text/am_train.txt --fonts data/fonts \
    --dict dict/amharic_dict_v1.txt --out $L -n "$N_LONG" --workers "$WORKERS" --min-len 40 --max-len 120
  # paths relative to the repo root (the stage's data_dir)
  sed "s|^images/|$L/images/|" $L/labels.txt | shuf --random-source=<(yes) > $L/all.txt
  head -n 2000 $L/all.txt > $L/val.txt
  tail -n +2001 $L/all.txt > $L/train.txt
  rm $L/all.txt
fi

# 3. 200k short lines from s1, so the model keeps reading short fields
if [[ ! -f out/synth_v1/train_rel.txt ]]; then
  head -n 200000 out/synth_v1/train.txt | sed "s|^images/|out/synth_v1/images/|" > out/synth_v1/train_rel.txt
fi

if [[ "${PREP_ONLY:-0}" == 1 ]]; then echo "$(ts) prep done"; exit 0; fi
[[ -f $FROM.pdparams ]] || { echo "missing $FROM.pdparams"; exit 1; }

# 4. image sizes for ds_width batching (grouped by aspect ratio; padding every line to
#    1920 px wrecked BatchNorm statistics in the first long run)
for f in data/fidel/paddle/train.txt $L/train.txt out/synth_v1/train_rel.txt; do
  [[ -f ${f%.txt}_wh.txt ]] || $PY scripts/add_wh.py --data-dir . "$f"
done

# 5. validation: held-out Fidel train lines + long synthetic lines
cat data/fidel/paddle/val.txt $L/val.txt > logs/val_$RUN.txt
wc -l data/fidel/paddle/train.txt $L/train.txt out/synth_v1/train_rel.txt logs/val_$RUN.txt
df -h / | tail -1

mkdir -p configs/gen
$PY scripts/make_rec_config.py --stage long --data-dir "$W" \
  --train "$W/data/fidel/paddle/train_wh.txt" "$W/$L/train_wh.txt" "$W/out/synth_v1/train_rel_wh.txt" \
  --ratio 1.0 1.0 1.0 --ds-width --val "$W/logs/val_$RUN.txt" \
  --checkpoint "$W/$FROM" --save-dir "$W/runs/$RUN" --epochs "$EPOCHS" --eval-every 3000 \
  --out "configs/gen/rec_$RUN.yml"
cp "configs/gen/rec_$RUN.yml" "logs/rec_$RUN.yml"

echo "$(ts) training $RUN"
(cd third_party/PaddleOCR && $PY tools/train.py -c "$W/configs/gen/rec_$RUN.yml") > "logs/train_$RUN.log" 2>&1
echo "$(ts) training finished"
grep "best metric" "logs/train_$RUN.log" | tail -1
echo "$(ts) picking the best checkpoint at native width"
bash scripts/pick_best.sh "configs/gen/rec_$RUN.yml" "runs/$RUN" "logs/val_$RUN.txt"

echo "$(ts) Fidel test eval"
$PY scripts/eval_rec.py -c "configs/gen/rec_$RUN.yml" --model "runs/$RUN/best_accuracy" \
  --fidel data/fidel/test_labels.csv --images data/fidel/test --types typed handwritten synthetic \
  --out "runs/$RUN/eval_fidel.tsv" 2>&1 | grep -vE "^[IW][0-9]{4}|ppocr INFO|encryption"
echo "$(ts) done"
