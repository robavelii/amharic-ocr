#!/usr/bin/env bash
# Runs ON the box: spend the remaining box time on v6m. Starts from v6m_scan if it beat v6m on
# the constitution scan lines (then continues it at half the rate), else from v6m with heavier
# scan damage. The budget is whatever is left before END_BY (UTC), minus time for its evals,
# the export and the stop.
# Env: END_BY ("02:00 tomorrow" style date string; default 2026-12-17 00:45 UTC)
cd /workspace/amharic-ocr
ts() { date '+%F %T'; }
END_BY="${END_BY:-2026-12-17 00:45 UTC}"
cer() {  # constitution test CER (before, after) from a long2-style run log
  awk '/data\/real\/constitution test:/{c=1; next} c && $1=="all"{gsub("%","",$3); print $3; c=0}' "$1"
}
mapfile -t c < <(cer logs/run_v6m_scan.log 2>/dev/null)
if [[ ${#c[@]} -eq 2 && -f runs/v6m_scan/best_accuracy.pdparams ]] && awk "BEGIN{exit !(${c[1]} < ${c[0]})}"; then
  FROM=runs/v6m_scan/best_accuracy; FROM_CFG=configs/gen/rec_v6m_scan.yml; SCAN=0.8; LR=5e-5
  echo "$(ts) v6m_scan beat v6m on the constitution (${c[1]}% vs ${c[0]}%): continuing it"
else
  FROM=runs/v6m/long/best_accuracy; FROM_CFG=configs/gen/rec_v6m_long.yml; SCAN=1.0; LR=1e-4
  echo "$(ts) v6m_scan did not beat v6m on the constitution (${c[*]:-no scores}): from v6m, heavier scan damage"
fi
left=$(( $(date -d "$END_BY" +%s) - $(date +%s) ))
hours=$(awk "BEGIN{printf \"%.2f\", $left / 3600}")
if awk "BEGIN{exit !($hours < 0.75)}"; then echo "$(ts) only ${hours}h before $END_BY: skipping"; echo "$(ts) done"; exit 0; fi
echo "$(ts) budget ${hours}h (until $END_BY)"
MODEL=v6_medium RUN=v6m_scan2 FROM=$FROM FROM_CFG=$FROM_CFG SCAN=$SCAN LR=$LR EPOCHS="${EPOCHS:-10}" \
  MAX_HOURS="$hours" bash scripts/run_long2.sh
