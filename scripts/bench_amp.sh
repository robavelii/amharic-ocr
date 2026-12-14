#!/usr/bin/env bash
# Runs ON the box: compare training throughput for precision/batch variants of a rec config.
#   bash scripts/bench_amp.sh configs/gen/rec_s1.yml [seconds per variant, default 150]
# Prints steady-state samples/s (mean of the last 6 log lines) and peak VRAM per variant.
set -uo pipefail
cd /workspace/amharic-ocr
BASE="${1:?config}"; SECS="${2:-150}"; PY=$PWD/.venv/bin/python
mkdir -p /tmp/bench
head -n 100000 "$($PY -c "import yaml,sys;print(yaml.safe_load(open('$BASE'))['Train']['dataset']['label_file_list'][0])")" > /tmp/bench/train.txt

variant() {  # name amp level bs
  $PY - "$BASE" "/tmp/bench/$1.yml" "$2" "$3" "$4" <<'EOF'
import sys, yaml
src, dst, amp, level, bs = sys.argv[1:6]
c = yaml.safe_load(open(src))
g = c["Global"]
g.update(epoch_num=100, eval_batch_step=[0, 10**9], save_model_dir=f"/tmp/bench/{dst.split('/')[-1][:-4]}",
         print_batch_step=10, use_amp=amp == "1")
if amp == "1":
    g.update(amp_level=level, amp_dtype="float16", scale_loss=1024.0, use_dynamic_loss_scaling=True)
c["Train"]["dataset"]["label_file_list"] = ["/tmp/bench/train.txt"]
c["Train"]["sampler"]["first_bs"] = int(bs)
c["Train"]["loader"]["batch_size_per_card"] = int(bs)
open(dst, "w").write(yaml.safe_dump(c, sort_keys=False, allow_unicode=True))
EOF
  (cd third_party/PaddleOCR && timeout "$SECS" $PY tools/train.py -c "/tmp/bench/$1.yml") > "/tmp/bench/$1.log" 2>&1
  local ips mem loss
  ips=$(grep -oE "ips: [0-9.]+" "/tmp/bench/$1.log" | tail -6 | awk '{s+=$2} END {if (NR) printf "%.0f", s/NR; else print "n/a"}')
  mem=$(grep -oE "max_mem_reserved: [0-9]+" "/tmp/bench/$1.log" | tail -1 | awk '{print $2}')
  loss=$(grep -oE "CTCLoss: [0-9.a-z]+" "/tmp/bench/$1.log" | tail -1 | awk '{print $2}')
  printf "%-14s %8s samples/s  %8s MB  CTC %s\n" "$1" "$ips" "${mem:-n/a}" "${loss:-n/a}"
  grep -m1 -E "Error|Traceback" "/tmp/bench/$1.log" && tail -3 "/tmp/bench/$1.log"
}

variant fp32_bs128 0 - 128
variant ampO1_bs128 1 O1 128
variant ampO2_bs128 1 O2 128
variant ampO2_bs256 1 O2 256
