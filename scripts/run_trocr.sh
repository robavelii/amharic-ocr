#!/usr/bin/env bash
# Runs ON the box: TrOCR challenger (microsoft/trocr-base-printed, char vocabulary),
# short lines only, then a like-for-like short-line comparison with the PaddleOCR models.
#   nohup bash scripts/run_trocr.sh > logs/run_trocr.log 2>&1 &
# Env: MAX_HOURS (4, hard budget), EPOCHS (2)
# Uses .venv-trocr (system torch + transformers, plus rapidfuzz).
set -euo pipefail
cd /workspace/amharic-ocr
MAX_HOURS="${MAX_HOURS:-4}"; EPOCHS="${EPOCHS:-2}"; R=runs/trocr
W=$PWD; PY=$W/.venv/bin/python; TPY=$W/.venv-trocr/bin/python
export HF_HOME=/workspace/hf
ts() { date '+%F %T'; }

if pgrep -f "[v]llm serve" >/dev/null; then echo "vLLM is running and holds the GPU; stop it first"; exit 1; fi
[[ -x $TPY ]] || { echo "missing .venv-trocr: python3 -m venv --system-site-packages .venv-trocr && .venv-trocr/bin/pip install rapidfuzz"; exit 1; }

# 800k synthetic s1 lines (more than the time budget can use) and short real lines from
# Fidel train (<= 25 chars), all relative to the repo root.
head -n 800000 out/synth_v1/train.txt | sed "s|^images/|out/synth_v1/images/|" > logs/trocr_s1_rel.txt
awk -F'\t' 'length($2) <= 25' data/fidel/paddle/train.txt > logs/trocr_fidel_short_train.txt
# Shared short-line test sets (same files for every model):
#   synthetic: held-out s1 lines; fidel: Fidel TEST typed/handwritten/synthetic lines <= 25 chars
sed "s|^images/|out/synth_v1/images/|" out/synth_v1/val.txt > logs/short_test_synth.txt
$PY - <<'EOF'
import csv
keep = {"typed", "handwritten", "synthetic"}
with open("logs/short_test_fidel.txt", "w", encoding="utf-8") as f:
    for r in csv.DictReader(open("data/fidel/test_labels.csv", encoding="utf-8")):
        t = " ".join(r["line_text"].split())
        if r["type"] in keep and 0 < len(t) <= 25:
            f.write(f"data/fidel/test/{r['image_filename']}\t{t}\n")
EOF
wc -l logs/trocr_fidel_short_train.txt logs/short_test_synth.txt logs/short_test_fidel.txt

echo "$(ts) training trocr (budget ${MAX_HOURS}h)"
$TPY scripts/trocr_train.py --data-dir "$W" \
  --train "$W/logs/trocr_s1_rel.txt" "$W/logs/trocr_fidel_short_train.txt" \
  --val "$W/logs/short_test_synth.txt" --out "$R" --epochs "$EPOCHS" --max-hours "$MAX_HOURS" \
  > logs/train_trocr.log 2>&1 || { echo "$(ts) trocr training failed"; tail -n 20 logs/train_trocr.log; exit 1; }
grep -E "new best|finished" logs/train_trocr.log | tail -2

echo "$(ts) short-line comparison (CER on lines <= 25 chars)"
for t in synth fidel; do
  $TPY scripts/trocr_train.py --eval-only --out "$R" --data-dir "$W" --labels "logs/short_test_$t.txt" \
    --report "$R/eval_short_$t.tsv" 2>&1 | grep "^trocr"
  for m in s1:configs/gen/rec_s1.yml:runs/s1/best_accuracy long:configs/gen/rec_long.yml:runs/long/best_accuracy \
           mobile:configs/gen/rec_mobile_long.yml:runs/mobile/long/best_accuracy \
           v6m:configs/gen/rec_v6m_long.yml:runs/v6m/long/best_accuracy; do
    IFS=: read -r name cfg model <<< "$m"
    [[ -f $cfg && -f $model.pdparams ]] || continue
    echo "  $name:"
    $PY scripts/eval_rec.py -c "$cfg" --model "$model" --labels "logs/short_test_$t.txt" --images "$W" 2>&1 \
      | grep -E "^(all|type)" | sed 's/^/    /'
  done
done
echo "$(ts) done"
