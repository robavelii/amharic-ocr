#!/usr/bin/env bash
# box.sh: work on the vast.ai GPU box that ~/vast-tagger.sh rented.
#
#   scripts/box.sh ssh [cmd...]   shell (or one command) on the box
#   scripts/box.sh push           rsync this repo to /workspace/amharic-ocr (code only)
#   scripts/box.sh pull <remote> <local>   copy results back (checkpoints, logs)
#   scripts/box.sh up <local> <remote>     copy data to the box (rsync, skips files already there)
#   scripts/box.sh gpu            nvidia-smi summary + whether vLLM is holding the GPU
#
# Instance id comes from ~/.vast-tagger/instance_id (override with INSTANCE_ID).
set -euo pipefail
cd "$(dirname "$0")/.."

SSH_KEY="${SSH_KEY:-$HOME/.ssh/vast_ed25519}"
INSTANCE_ID="${INSTANCE_ID:-$(cat "$HOME/.vast-tagger/instance_id")}"
REMOTE_DIR=/workspace/amharic-ocr

url="$(vastai ssh-url "$INSTANCE_ID" 2>/dev/null | tail -1)"
[[ "$url" =~ ssh://([^@]+)@([^:]+):([0-9]+) ]] || { echo "no SSH address: $url" >&2; exit 1; }
USER_HOST="${BASH_REMATCH[1]}@${BASH_REMATCH[2]}"
PORT="${BASH_REMATCH[3]}"
SSH=(ssh -i "$SSH_KEY" -p "$PORT" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o LogLevel=ERROR)

case "${1:-}" in
  ssh)  shift; if [[ $# -gt 0 ]]; then "${SSH[@]}" -o BatchMode=yes "$USER_HOST" "$@"; else exec "${SSH[@]}" "$USER_HOST"; fi ;;
  push) rsync -az --delete --exclude .git --exclude .venv/ --exclude .venv-trocr/ --exclude .venv-export/ --exclude .venv-tools/ --exclude export/ --exclude third_party/ --exclude data/ --exclude out/ --exclude runs/ --exclude logs/ --exclude output/ --exclude configs/gen/ \
          -e "ssh -i $SSH_KEY -p $PORT -o LogLevel=ERROR" ./ "$USER_HOST:$REMOTE_DIR/" && echo "pushed to $REMOTE_DIR" ;;
  up)   rsync -az --info=progress2 -e "ssh -i $SSH_KEY -p $PORT -o LogLevel=ERROR" "$2" "$USER_HOST:$3" ;;
  pull) rsync -az --info=progress2 -e "ssh -i $SSH_KEY -p $PORT -o LogLevel=ERROR" "$USER_HOST:$2" "$3" ;;
  gpu)  "${SSH[@]}" -o BatchMode=yes "$USER_HOST" \
          'nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader; pgrep -fa "vllm serve" | cut -c1-120 || echo "vLLM: not running"' ;;
  *)    sed -n '2,9p' "$0"; exit 1 ;;
esac
