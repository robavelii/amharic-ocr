#!/usr/bin/env bash
# Runs on your LAPTOP: one-screen status of the training box.
#   scripts/status.sh          once
#   watch -n 60 scripts/status.sh
cd "$(dirname "$0")/.."

id="$(cat "$HOME/.vast-tagger/instance_id" 2>/dev/null)"
credit="$(vastai show user --raw 2>/dev/null | jq -r '.credit // empty')"
dph="$(vastai show instance "$id" --raw 2>/dev/null | jq -r '.dph_total // empty')"
if [[ -n "$credit" && -n "$dph" ]]; then
  printf "credit \$%.2f at \$%.3f/hr  ->  about %.0f hours of box time left\n" "$credit" "$dph" "$(echo "$credit / $dph" | bc -l)"
fi

scripts/box.sh ssh 'bash -s' 2>/dev/null <<'REMOTE'
cd /workspace/amharic-ocr
echo "box time $(date '+%F %H:%M')   disk $(df -h / | awk 'NR==2{print $4" free"}')"
echo "gpu  $(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader)"
echo
echo "== queue"
grep -v setlocale logs/queue.log 2>/dev/null | tail -n 4 | sed 's/^/  /'
echo
echo "== phases"
for f in logs/train_s1.log logs/train_long.log logs/train_det.log logs/train_mobile_s1.log \
         logs/train_mobile_long.log logs/train_v6m_s1.log logs/train_v6m_long.log; do
  [[ -f $f ]] || continue
  name="$(basename "$f" .log | sed 's/^train_//')"
  last="$(grep "epoch: \[" "$f" | tail -1)"
  prog="$(echo "$last" | grep -oE "epoch: \[[0-9]+/[0-9]+\]|global_step: [0-9]+|ips: [0-9]+|eta: [0-9:]+" | tr '\n' ' ' | sed 's/global_step: /step /; s/ips: \([0-9]*\)/\1 per s,/')"
  best="$(grep "best metric" "$f" | tail -1 | grep -oE "acc: [0-9.]+|norm_edit_dis: [0-9.]+|hmean: [0-9.]+|best_epoch: [0-9]+" | tr '\n' ' ')"
  age=$(( $(date +%s) - $(stat -c %Y "$f") ))
  state="running"; [[ $age -gt 300 ]] && state="idle ${age}s (finished or stopped)"
  echo "  $name  [$state]"
  [[ -n "$prog" ]] && echo "    now:  $prog"
  [[ -n "$best" ]] && echo "    best (held-out val): $best"
done
if [[ -f logs/train_trocr.log ]]; then
  echo "  trocr"
  echo "    now:  $(grep -E "^epoch .* step" logs/train_trocr.log | tail -1)"
  echo "    best (held-out val): $(grep "new best" logs/train_trocr.log | tail -1 | sed 's/^ *//')"
fi
for f in logs/run_*.log; do
  grep -qE "^type +lines +CER" "$f" 2>/dev/null || continue
  echo "  Fidel test, $(basename "$f" .log | sed 's/^run_//'):"
  sed -n '/^type  *lines  *CER/,/^per-line/p' "$f" | grep -v per-line | sed 's/^/    /'
done
echo
echo "== data prep"
for f in logs/prep_long.log logs/prep_det.log; do
  [[ -f $f ]] && echo "  $(basename "$f" .log): $(grep -av setlocale "$f" | tail -c 300 | tr '\r' '\n' | grep -v '^$' | tail -1 | cut -c1-80)"
done
echo
echo "== last HF backup"
for f in logs/sync_*.log; do echo "  $(tail -n 1 "$f" | cut -c1-100)"; done
REMOTE
