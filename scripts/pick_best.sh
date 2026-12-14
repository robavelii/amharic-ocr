#!/usr/bin/env bash
# Runs ON the box: choose a long-stage run's best checkpoint by native-width CER on its
# validation lines, and make it the run's best_accuracy.*. PaddleOCR's own eval pads every
# line to 1920 px, which doesn't match ds_width training, so its "best" is unreliable.
# The padded-eval pick is kept as best_padval.*.
#   bash scripts/pick_best.sh <config.yml> <run dir> <val label file>
set -euo pipefail
cd /workspace/amharic-ocr
CFG="$1"; D="$2"; VAL="$3"; PY=.venv/bin/python
best=""; best_cer=999
for m in "$D"/iter_epoch_*.pdparams "$D"/latest.pdparams "$D"/best_accuracy.pdparams; do
  [[ -f $m ]] || continue
  m="${m%.pdparams}"
  cer="$($PY scripts/eval_rec.py -c "$CFG" --model "$m" --labels "$VAL" --images . 2>/dev/null \
        | awk '$1=="all"{gsub("%","",$3); print $3}' || true)"
  echo "  $(basename "$m"): native val CER ${cer:-?}%"
  [[ -n $cer ]] || continue
  if awk "BEGIN{exit !($cer < $best_cer)}"; then best="$m"; best_cer="$cer"; fi
done
[[ -n $best ]] || { echo "no checkpoint could be scored"; exit 1; }
echo "  picked $(basename "$best") (native val CER $best_cer%)"
if [[ "$(basename "$best")" != best_accuracy ]]; then
  for ext in pdparams pdopt states; do
    [[ -f $D/best_accuracy.$ext ]] && mv "$D/best_accuracy.$ext" "$D/best_padval.$ext"
    [[ -f $best.$ext ]] && cp "$best.$ext" "$D/best_accuracy.$ext"
  done
fi
rm -f "$D"/iter_epoch_*.pdopt  # optimizer states are 2x the weights; keep latest.pdopt only
