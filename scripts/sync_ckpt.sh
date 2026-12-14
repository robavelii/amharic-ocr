#!/usr/bin/env bash
# Runs ON the box: back up a run to a private Hugging Face model repo.
# Uploads go box -> HF directly (the box's uplink is fast; your laptop's route isn't).
#
#   bash scripts/sync_ckpt.sh s1            upload once
#   bash scripts/sync_ckpt.sh s1 --every 60 upload every 60 minutes until the run's log says done
#
# Repo: $HF_REPO, default robavelii/amharic-ocr (private).
# Uploads best_accuracy + latest weights, run config, train log, eval results.
# Optimizer state (.pdopt) is included only with --with-opt (needed to resume, ~2x size).
set -euo pipefail
cd /workspace/amharic-ocr
HF=.venv/bin/hf
RUN="${1:?usage: sync_ckpt.sh <run> [--every MIN] [--with-opt]}"; shift
EVERY=0; OPT=0
while [[ $# -gt 0 ]]; do
  case "$1" in --every) EVERY="$2"; shift 2 ;; --with-opt) OPT=1; shift ;; *) echo "bad arg $1"; exit 1 ;; esac
done

user="$($HF auth whoami 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | sed -n 's/^ *user: *//p' | head -1)"
[[ -n "$user" ]] || { echo "not logged in: run  .venv/bin/hf auth login  on the box"; exit 1; }
REPO="${HF_REPO:-robavelii/amharic-ocr}"
echo "hf user $user -> $REPO"

upload() {
  local stage; stage="$(mktemp -d)"
  local d="runs/$RUN"
  [[ -d $d ]] || { echo "no $d yet"; return 0; }
  # top-level files plus one level of sub-runs (e.g. runs/mobile/s1), keeping their paths
  while IFS= read -r f; do
    rel="${f#$d/}"
    case "$(basename "$f")" in
      best_accuracy.pdopt|latest.pdopt) [[ $OPT -eq 1 ]] || continue ;;
    esac
    mkdir -p "$stage/$(dirname "$rel")"
    ln -s "$PWD/$f" "$stage/$rel"
  done < <(find "$d" -maxdepth 2 -type f \( -name 'best_accuracy.*' -o -name 'latest.*' \
             -o -name config.yml -o -name 'eval_*.tsv' \) 2>/dev/null)
  for f in logs/train_"$RUN"*.log "logs/run_$RUN.log" logs/rec_"$RUN"*.yml "logs/$RUN.yml"; do [[ -f $f ]] && ln -s "$PWD/$f" "$stage/$(basename "$f")"; done
  $HF upload "$REPO" "$stage" "runs/$RUN" --repo-type model --private \
    --commit-message "$RUN checkpoint $(date -u '+%F %H:%M UTC')" >/dev/null
  rm -rf "$stage"
  echo "$(date '+%F %T') uploaded runs/$RUN to https://huggingface.co/$REPO"
}

upload
if [[ $EVERY -gt 0 ]]; then
  # until the run's log says done, or its runner is gone (failed): then one last upload
  while ! grep -q " done$" "logs/run_$RUN.log" 2>/dev/null && pgrep -f "^bash scripts/run_$RUN.sh" >/dev/null; do
    sleep $((EVERY * 60))
    upload || echo "$(date '+%F %T') upload failed, will retry"
  done
  upload
fi
