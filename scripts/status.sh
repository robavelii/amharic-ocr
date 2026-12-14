#!/usr/bin/env bash
# Runs on your LAPTOP: credit, then the box's own status (scripts/box_status.sh).
# Without the laptop: the box publishes the same status to STATUS.txt in the HF repo.
#   scripts/status.sh          once
#   watch -n 60 scripts/status.sh
cd "$(dirname "$0")/.."

id="$(cat "$HOME/.vast-tagger/instance_id" 2>/dev/null)"
credit="$(vastai show user --raw 2>/dev/null | jq -r '.credit // empty')"
dph="$(vastai show instance "$id" --raw 2>/dev/null | jq -r '.dph_total // empty')"
if [[ -n "$credit" && -n "$dph" ]]; then
  printf "credit \$%.2f at \$%.3f/hr  ->  about %.0f hours of box time left\n" "$credit" "$dph" "$(echo "$credit / $dph" | bc -l)"
fi

scripts/box.sh ssh 'bash /workspace/amharic-ocr/scripts/box_status.sh' 2>/dev/null | grep -v setlocale
