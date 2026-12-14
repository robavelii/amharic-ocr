#!/usr/bin/env bash
# Runs ON the GPU box. Fetches open-licensed data only (see docs/plan-review.md):
#   fonts   Noto Sans/Serif Ethiopic, Abyssinica SIL (SIL OFL) from google/fonts
#   text    AfriBERTa Amharic corpus (Apache-2.0)
#   fidel   Fidel line images + labels (MIT), ~16 GB zipped; zips are deleted after unpacking
#
#   bash scripts/fetch_data.sh [fonts|text|fidel|all]
set -euo pipefail
cd /workspace/amharic-ocr
D=data
what="${1:-all}"
HF=https://huggingface.co/datasets

fonts() {
  mkdir -p $D/fonts
  local base=https://github.com/google/fonts/raw/main/ofl
  curl -sfL -o "$D/fonts/NotoSansEthiopic-VF.ttf"  "$base/notosansethiopic/NotoSansEthiopic%5Bwdth,wght%5D.ttf"
  curl -sfL -o "$D/fonts/NotoSerifEthiopic-VF.ttf" "$base/notoserifethiopic/NotoSerifEthiopic%5Bwdth,wght%5D.ttf"
  curl -sfL -o "$D/fonts/AbyssinicaSIL-Regular.ttf" "$base/abyssinicasil/AbyssinicaSIL-Regular.ttf"
  .venv/bin/python scripts/instance_fonts.py $D/fonts
  ls -la $D/fonts
}

text() {
  mkdir -p $D/text && cd $D/text
  for s in train eval; do
    [[ -f $s.zip ]] || curl -sfL -o $s.zip "$HF/castorini/afriberta-corpus/resolve/main/amharic/$s.zip"
    python3 -m zipfile -e $s.zip afriberta_$s
  done
  cd - >/dev/null
  # one sentence per line, whitespace-normalised, deduplicated
  find $D/text/afriberta_train -type f -name '*.txt' -exec cat {} + \
    | .venv/bin/python -c "import sys
seen=set()
for l in sys.stdin:
    l=' '.join(l.split())
    if len(l)>=3 and l not in seen:
        seen.add(l); print(l)" > $D/text/am_train.txt
  find $D/text/afriberta_eval -type f -name '*.txt' -exec cat {} + | awk 'NF' > $D/text/am_eval.txt
  wc -l $D/text/am_train.txt $D/text/am_eval.txt
}

fidel() {
  mkdir -p $D/fidel && cd $D/fidel
  for f in train_labels.csv test_labels.csv README.md; do
    [[ -f $f ]] || curl -sfL -o $f "$HF/Muller01/fidel-dataset/resolve/main/$f"
  done
  for s in test train; do
    if [[ ! -d $s ]]; then
      # hf download resumes after dropped connections (curl died at 1% on this host)
      ../../.venv/bin/hf download Muller01/fidel-dataset "$s.zip" --repo-type dataset --local-dir . >/dev/null
      python3 -m zipfile -e $s.zip . && rm -rf __MACOSX && find $s -name .DS_Store -delete
      rm -f $s.zip
    fi
    echo "$s: $(find $s -type f -name '*.png' | wc -l) images"
  done
}

case "$what" in
  fonts) fonts ;; text) text ;; fidel) fidel ;;
  all) fonts; text; fidel ;;
  *) echo "usage: $0 [fonts|text|fidel|all]"; exit 1 ;;
esac
df -h / | tail -1
