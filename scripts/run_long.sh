#!/usr/bin/env bash
# Runs ON the box: long-line stage (48 px high, width/8 CTC steps, labels up to 120 chars),
# continuing from s1. Data mix per epoch: Fidel train lines cropped to their ink (typed +
# handwritten + synthetic), long synthetic lines, and 200k short s1 lines so short-field
# accuracy isn't forgotten. Batches are grouped by aspect ratio (ds_width) and lines with
# fewer CTC steps than they need are dropped (scripts/add_wh.py --min-margin).
#   nohup bash scripts/run_long.sh > logs/run_long.log 2>&1 &
# Env: N_LONG (400000), EPOCHS (5), MAX_HOURS (8, hard budget), BS (32; halved on GPU OOM),
#      FROM (runs/s1/best_accuracy), RUN (long),
#      PREP_ONLY=1 renders data only (run it on spare CPU while the previous phase trains),
#      WORKERS (64; use 8 while another phase trains: the container gets 32 effective cores)
set -euo pipefail
cd /workspace/amharic-ocr
N_LONG="${N_LONG:-400000}"; EPOCHS="${EPOCHS:-5}"; RUN="${RUN:-long}"; MAX_HOURS="${MAX_HOURS:-8}"
BS="${BS:-32}"; FROM="${FROM:-runs/s1/best_accuracy}"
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
# 1b. crop Fidel lines to their ink: its "synthetic" lines are ~75% white margin, which at
#     48 px leaves too few CTC steps. Test images too, for a like-for-like test score.
if [[ -f data/fidel/paddle/train.txt && ! -f data/fidel/paddle/train_crop.txt ]]; then
  echo "$(ts) cropping Fidel lines"
  $PY scripts/crop_lines.py labels --root . --out-dir data/fidel/train_crop --workers 8 \
    data/fidel/paddle/train.txt data/fidel/paddle/val.txt
fi
if [[ -d data/fidel/test && ! -d data/fidel/test_crop ]]; then
  $PY scripts/crop_lines.py dir data/fidel/test data/fidel/test_crop --workers 8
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

# 4. image sizes for ds_width batching, dropping lines with < 10% spare CTC steps
#    (version tag in the name so stale lists from before the filter are never reused)
for f in data/fidel/paddle/train_crop.txt $L/train.txt out/synth_v1/train_rel.txt; do
  [[ -f ${f%.txt}_wh.txt && ${f%.txt}_wh.txt -nt scripts/add_wh.py ]] \
    || $PY scripts/add_wh.py --data-dir . --workers 16 --min-margin 1.1 "$f"
done

# 5. validation: held-out (cropped) Fidel train lines + long synthetic lines
cat data/fidel/paddle/val_crop.txt $L/val.txt > logs/val_$RUN.txt
wc -l data/fidel/paddle/train_crop_wh.txt $L/train_wh.txt out/synth_v1/train_rel_wh.txt logs/val_$RUN.txt
df -h / | tail -1

mkdir -p configs/gen
make_config() {
  $PY scripts/make_rec_config.py --stage long --data-dir "$W" \
    --train "$W/data/fidel/paddle/train_crop_wh.txt" "$W/$L/train_wh.txt" "$W/out/synth_v1/train_rel_wh.txt" \
    --ratio 1.0 1.0 1.0 --ds-width --val "$W/logs/val_$RUN.txt" --bs "$1" \
    --checkpoint "$W/$FROM" --save-dir "$W/runs/$RUN" --epochs "$EPOCHS" --eval-every 3000 \
    --out "configs/gen/rec_$RUN.yml"
  cp "configs/gen/rec_$RUN.yml" "logs/rec_$RUN.yml"
}

train() {
  echo "$(ts) training $RUN (batch $BS, budget ${MAX_HOURS}h)"
  set +e
  (cd third_party/PaddleOCR && timeout "${MAX_HOURS}h" $PY tools/train.py -c "$W/configs/gen/rec_$RUN.yml") \
    > "logs/train_$RUN.log" 2>&1
  rc=$?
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
bash scripts/pick_best.sh "configs/gen/rec_$RUN.yml" "runs/$RUN" "logs/val_$RUN.txt"

# before (s1, with its own config) and after, on cropped and raw Fidel test images
for mc in "$FROM:configs/gen/rec_s1.yml" "runs/$RUN/best_accuracy:configs/gen/rec_$RUN.yml"; do
  m="${mc%%:*}"; cfg="${mc#*:}"; [[ -f $cfg ]] || cfg="configs/gen/rec_$RUN.yml"
  for imgs in data/fidel/test_crop data/fidel/test; do
    echo "$(ts) Fidel test: $m on $imgs"
    out=""; [[ $m == runs/$RUN/best_accuracy && $imgs == data/fidel/test_crop ]] && out="--out runs/$RUN/eval_fidel.tsv"
    $PY scripts/eval_rec.py -c "$cfg" --model "$m" \
      --fidel data/fidel/test_labels.csv --images "$imgs" --types typed handwritten synthetic $out 2>&1 \
      | grep -vE "^[IW][0-9]{4}|ppocr INFO|encryption" || true
  done
done
echo "$(ts) done"
