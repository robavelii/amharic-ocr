#!/usr/bin/env bash
# Runs ON the box: one-screen status of the training queue. Used by scripts/status.sh
# (laptop, over SSH) and scripts/heartbeat.sh (box, published to Hugging Face).
cd /workspace/amharic-ocr
echo "box time $(date -u '+%F %H:%M UTC')   disk $(df -h / | awk 'NR==2{print $4" free"}')"
echo "gpu  $(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader)"

# alerts first: what would leave the GPU idle
trainers="$(pgrep -fc "^/workspace/amharic-ocr/.venv[^ ]*/bin/python (tools/train.py|scripts/trocr_train.py)")"
queue_up="$(pgrep -fc "^bash scripts/[q]ueue.sh")"
runner="$(pgrep -fo "^bash scripts/[r]un_[a-z0-9_]+\.sh" | xargs -r ps -o args= -p | awk '{print $2}')"
alerts=()
if [[ $trainers -eq 0 && -n $runner ]]; then
  echo "note: $runner is between training and scoring (eval, export or sync): low GPU use is expected"
elif [[ $trainers -eq 0 ]]; then
  alerts+=("no training process is running: the GPU is idle")
fi
[[ $queue_up -eq 0 ]] && alerts+=("the queue is not running")
while read -r l; do alerts+=("$l"); done < <(grep -hE "FAILED|WARNING: the stop" logs/queue*.log logs/stop_at.log 2>/dev/null | cut -c1-140)
avail_kb="$(df --output=avail / | tail -1)"
[[ $avail_kb -lt 8000000 ]] && alerts+=("disk under 8 GB free")
if [[ ${#alerts[@]} -gt 0 ]]; then
  echo; echo "== ALERTS"; printf '  ! %s\n' "${alerts[@]}"
fi
echo
echo "== queue"
# the log the running queue writes to (its stdout); with no queue running, the newest one
QLOG=""
for pid in $(pgrep -f "^bash scripts/[q]ueue.sh"); do
  l="$(readlink "/proc/$pid/fd/1" 2>/dev/null)"; [[ $l == */logs/queue*.log ]] && QLOG="$l"
done
[[ -n $QLOG ]] || QLOG="$(ls -t logs/queue*.log 2>/dev/null | head -1)"
[[ -n $QLOG ]] && echo "  ($(basename "$QLOG"))"
[[ -n $QLOG ]] && grep -v setlocale "$QLOG" | tail -n 5 | sed 's/^/  /'
echo
echo "== phases"
for f in logs/train_s1.log logs/train_det.log logs/train_long.log logs/train_mobile_s1.log \
         logs/train_mobile_long.log logs/train_v6m_s1.log logs/train_v6m_long.log logs/train_long2.log \
         logs/train_v6m_scan.log logs/train_mobile_scan.log logs/train_server_scan.log logs/train_v6m_scan2.log; do
  [[ -f $f ]] || continue
  name="$(basename "$f" .log | sed 's/^train_//')"
  last="$(grep "epoch: \[" "$f" | tail -1)"
  prog="$(echo "$last" | grep -oE "epoch: \[[0-9]+/[0-9]+\]|global_step: [0-9]+|ips: [0-9]+|eta: [0-9:]+" | tr '\n' ' ' | sed 's/global_step: /step /; s/ips: \([0-9]*\)/\1 per s,/')"
  best="$(grep "best metric" "$f" | tail -1 | grep -oE "acc: [0-9.]+|norm_edit_dis: [0-9.]+|hmean: [0-9.]+|best_epoch: [0-9]+" | tr '\n' ' ')"
  age=$(( $(date +%s) - $(stat -c %Y "$f") ))
  state="running"; [[ $age -gt 600 ]] && state="no log for $((age / 60)) min (finished or stopped)"
  echo "  $name  [$state]"
  [[ -n "$prog" ]] && echo "    now:  $prog"
  [[ -n "$best" ]] && echo "    best (held-out val): $best"
done
if [[ -f logs/train_trocr.log ]]; then
  echo "  trocr"
  echo "    now:  $(grep -E "^epoch .* step" logs/train_trocr.log | tail -1)"
  echo "    best (held-out val): $(grep "new best" logs/train_trocr.log | tail -1 | sed 's/^ *//')"
fi
echo
echo "== results (Fidel test CER; test_crop = lines cropped to their ink)"
for f in logs/run_s1.log logs/run_det.log logs/run_long.log logs/run_mobile.log logs/run_v6m.log logs/run_trocr.log \
         logs/run_long2.log logs/run_v6m_scan.log logs/run_mobile_scan.log logs/run_server_scan.log logs/run_v6m_scan2.log; do
  [[ -f $f ]] || continue
  grep -qE "^(type|all) |hmean|^trocr |short-line" "$f" || continue
  echo "  -- $(basename "$f" .log | sed 's/^run_//')"
  grep -E "Fidel test|^type +lines|^(typed|handwritten|synthetic|all) +[0-9]|hmean|short-line|^trocr |^  [a-z0-9]+:$|^    (all|type) " "$f" \
    | grep -v "ppocr" | sed 's/^[0-9-]* [0-9:]* //; s/^/    /' | tail -n 40
done
echo
echo "== last HF backups"
for f in logs/sync_*.log; do echo "  $(tail -n 1 "$f" | cut -c1-100)"; done
