# amharic-ocr

Amharic OCR engine: PaddleOCR detection plus our own Amharic recognition model.
Plan: [docs/plan.md](docs/plan.md). Review and corrections: [docs/plan-review.md](docs/plan-review.md).

## Layout

| Path | What |
| --- | --- |
| `dict/build_dict.py`, `dict/amharic_dict_v1.txt` | Frozen recognition dictionary (468 entries). Never edit v1; write v2. |
| `synth/render_lines.py` | Synthetic line renderer with office-paper augmentations and font-coverage checks |
| `scripts/box.sh` | ssh, push, pull and gpu status for the vast.ai box (instance id from `~/.vast-tagger`) |
| `scripts/remote_setup.sh` | On the box: py3.12 venv, paddlepaddle-gpu 3.4.0 (cu129), PaddleOCR source |
| `scripts/fetch_data.sh` | On the box: open fonts, AfriBERTa Amharic text, Fidel |
| `scripts/instance_fonts.py` | Cuts static weight and width instances from variable Ethiopic fonts |
| `scripts/make_rec_config.py` | Builds a rec config from stock PP-OCRv5 server rec (stages `s1` = 48x320, `long` = 48x1920) |
| `scripts/eval_rec.py` | CER, WER and line accuracy at native aspect ratio, per Fidel type |
| `synth/render_pages.py` | Synthetic pages (letters, forms, tables, IDs) with line boxes for detection |
| `scripts/make_det_config.py` | Det config from stock PP-OCRv5 server det (fp32: AMP breaks DB DiceLoss) |
| `scripts/run_s1.sh`, `run_long.sh`, `run_det.sh` | One phase each, end to end; `PREP_ONLY=1` renders data on spare CPU |
| `scripts/queue.sh` | Chains phases so the GPU never idles; stops on a failed phase |
| `scripts/sync_ckpt.sh` | Hourly checkpoint backup from the box to HF `robavelii/amharic-ocr` (private) |
| `scripts/bench_amp.sh` | Throughput benchmark for precision and batch size |
| `scripts/patch_paddleocr.sh` | Local fixes for upstream PaddleOCR bugs (NumPy 2 in det cropping) |

On the box everything lives in `/workspace/amharic-ocr`. `box.sh push` syncs code only;
it never touches `.venv`, `third_party`, `data`, `out`, `runs`, `logs` or `configs/gen`.

## Run

```bash
scripts/box.sh push
scripts/box.sh gpu          # make sure vLLM isn't holding the card
scripts/box.sh ssh
```

On the box:

```bash
cd /workspace/amharic-ocr
bash scripts/remote_setup.sh            # once
bash scripts/fetch_data.sh all          # once; Fidel train is 11.5 GB
.venv/bin/python synth/render_lines.py --corpus data/text/am_train.txt --fonts data/fonts \
  --dict dict/amharic_dict_v1.txt --out out/synth_v1 -n 2000000 --workers 64 --max-len 25
# split labels.txt into train.txt / val.txt, then:
.venv/bin/python scripts/make_rec_config.py --stage s1 --data-dir $PWD/out/synth_v1 \
  --train $PWD/out/synth_v1/train.txt --val $PWD/out/synth_v1/val.txt \
  --save-dir $PWD/runs/s1 --out configs/gen/rec_s1.yml
cd third_party/PaddleOCR && nohup ../../.venv/bin/python tools/train.py -c ../../configs/gen/rec_s1.yml \
  > ../../logs/s1.log 2>&1 &
```

Label paths in configs must be absolute: PaddleOCR resolves them from the working
directory, not from `data_dir`.

## Phases

Queue on the box: `s1` (48x320 short lines, AMP O2, ~5.5 h) then `long` (48x1920, Fidel +
long synthetic + short lines, ~6-7 h) then `det` (synthetic pages, 4 h budget) then
`mobile` (PP-OCRv5 mobile rec, short then long lines, 2 h + 3 h budgets) then `v6m`
(PP-OCRv6 medium rec, same recipe) then `trocr` (TrOCR-base challenger with a character vocabulary,
short lines only, 4 h budget, then a like-for-like short-line comparison of every model) then
`long2` (server model continued from `long` at half the learning rate, Fidel handwriting sampled
3x, plus the 21,650 proclamation training lines once, 5 epochs / 6 h budget; ends with
before/after Fidel and proclamation test scores and the most frequent character confusions
from `scripts/confusions.py`) then `export` (CPU only: Paddle inference + ONNX for det
and each rec model under `export/`, each checked with `scripts/check_export.py`). Status from your laptop: `scripts/status.sh`; without it, the box publishes the same
status every 30 min to `STATUS.txt` in the private HF repo (`scripts/heartbeat.sh`).
The container gets 32 effective cores: render with 8 workers while a phase trains.

## Results so far

Best model, 16 Dec 2026: **`v6m_scan2`** (PP-OCRv6 medium), at **2.06% CER on the real
constitution scans** (63.5% of lines exact), 0.09% on proclamations and Fidel typed 2.82% /
handwritten 12.78%. Both plan targets are met (typed under 3%, handwritten under 15%).
For speed, `mobile_scan` is close behind at 2.34% and runs about 2.5x faster as ONNX.

Scan-style training: the `*_scan` runs continue a finished model on both proclamation
training sets, with `paddle_ext/scan_degrade.py` applied to 80% of proclamation lines: skew,
ink erosion or bleed, downscaling to 16-36 px, blur, binarisation or grey paper with faded ink,
noise and JPEG. The rendered proclamation pages are clean, and this makes them look like real
scans. `v6m_scan` continues `v6m` for 5 epochs, `mobile_scan` continues `mobile` for 3,
`server_scan` continues `long2` for 4. `v6m_scan2` continues `v6m_scan` for 10 more epochs at
half the learning rate (5e-5); `scripts/run_v6m_scan2.sh` picks that start point only if
`v6m_scan` beat `v6m` on the constitution. Every run picks its checkpoint with
`scripts/pick_best.sh` (lowest native-width val CER) and is scored by `scripts/run_long2.sh`
against its starting model on the same test sets.

All models, 15-16 Dec 2026. `long` and `long2` are PP-OCRv5 server, `mobile` is PP-OCRv5
mobile, `v6m` is PP-OCRv6 medium; `long2` continues `long` with Fidel handwriting sampled 3x
plus the clean proclamation lines. CER on line crops from the checkpoints, raw Fidel images for
typed lines in brackets:

| Model | Val CER | Constitution (scans) | Fidel typed | Fidel handwritten | Fidel synthetic | Proclamations | Proclamations, VG |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `long` | n/a | n/a | 2.85% (3.46%) | 16.10% | 0.14% | 1.01% | 2.38% |
| `long2` | 4.05% | 3.05% | 2.98% (3.60%) | 14.49% | 0.19% | 0.15% | 0.26% |
| `mobile` | 6.35% | 4.66% | 2.95% (3.62%) | 20.08% | 0.23% | 0.74% | 1.64% |
| `v6m` | 4.98% | 2.51% | 2.85% (3.45%) | 14.85% | 0.17% | 1.02% | 1.58% |
| `server_scan` | 4.04% | 2.39% | 2.92% (3.53%) | 14.86% | 0.23% | 0.13% | 0.60% |
| `mobile_scan` | 6.28% | 2.34% | 2.96% (3.65%) | 16.07% | 0.23% | 0.15% | **0.25%** |
| `v6m_scan` | 4.49% | 2.30% | **2.82% (3.40%)** | **12.72%** | 0.17% | 0.10% | 0.39% |
| **`v6m_scan2`** | **3.94%** | **2.06%** | **2.82% (3.40%)** | 12.78% | **0.16%** | **0.09%** | **0.25%** |

Training on clean rendered proclamation lines did not carry over to real scans: `long2` got
better on proclamations but worse on the constitution (3.05% against 2.51% for `v6m`). The
scan-style damage fixed that for every model, most of all for `mobile` (4.66% to 2.34%, line
accuracy 34% to 58%). `server_scan` learned little after its first epoch (val CER flat at
4.0-4.2%) and got worse on VG-font proclamations. `v6m_scan2`'s val CER moved between 3.94% and
4.66% over its 10 epochs; the pick was epoch 5.

Exports (`scripts/run_export.sh`, checked on 300 lines with 8 CPU threads): the ONNX models are
the fast path, at 21-22 ms/line for mobile and `mobile_scan`, 39-42 ms/line for server and
`server_scan`, and 54-64 ms/line for the v6m models. Paddle inference takes 640-1,060 ms/line on
the same lines. All seven ONNX rec models and the det model (Paddle inference only: paddle2onnx
2.1 can't convert it) are in the private HF repo under `export/`.
Detection finds 92.2% of lines on 30 synthetic pages (precision 98.4%), at 7.15 s/page.
TrOCR-base (`trocr`) lost badly on short lines: 10.05% CER on synthetic against about 0.7%
for the Paddle models, and 43% on Fidel against about 8%.

Fidel test, 15 Dec 2026, server model after `long` (lines cropped to their ink; raw
Fidel images in brackets): typed 3.10% (3.46%), synthetic 1.94%, handwritten 16.34%
(24.4%). Plan targets: typed under 3%, handwritten under 15%.

Real scanned pages, 15 Dec 2026: the 1995 FDRE Constitution as printed in the Federal
Negarit Gazeta (144 dpi, Amharic and English columns; `scripts/constitution_set.py`, test set
in the private HF repo under `testsets/constitution_1995`). 37 pages, 1,782 Amharic lines.
Labels come from Wikisource's typed text, corrected to what the print shows (it spells መሰረት,
writes 101 as ፩፻፩, has its own typos); 53 lines were checked or fixed by eye
(`labels/constitution_overrides.tsv`). Full pipeline (deskew, detect, keep Ethiopic lines,
read): server model **2.27% CER**, 58.5% of lines exact; mobile (mid-training) 4.46%.
Detection found essentially every line: 2.2% of the text falls between matched lines, almost
all of it lines dropped on purpose (crops that took in the English column).
"Loose" CER ignores spaces next to Ethiopic punctuation and treats ፥/፣ as one (they can't be
told apart at 144 dpi).

Born-digital federal proclamations, 15 Dec 2026: the PDFs listed on fjli.gov.et's National
Laws Center (`scripts/fetch_proclamations.py`, then `scripts/pdf_lines.py`). Pages are
rendered at 200 dpi and the labels come from the PDF's own text layer, so they are exact; these
are rendered pages, not scans. Of 307 distinct PDFs, 220 have their Amharic in legacy
non-Unicode fonts (VG2000 and others, about 1,550 pages; unusable until a font-to-Unicode
table exists) and 16 have a broken Unicode map that shifts the ለ, ደ and ፈ rows one code point
(ለ->ሇ); both kinds are skipped. Lines that overlap rejected text (English, legacy-font
masthead numbers) are dropped. The split is by law: 10 laws, 149 pages and 4,989 lines for test
(private HF repo, `testsets/proclamations`, with all 333 downloaded PDFs) and 83 laws and
21,650 lines for training (`data/proclamations_train_lines.tar`). Line crops: server model
**1.29% CER** (1.07% loose), 81.5% of lines exact; mobile (mid-training) 1.73% (1.25%).
The remaining errors are real misreads, mostly bold headings (የ read as ፻). Loose CER also
treats `:-`, `፡-` and `፦` as one, since the print draws them alike.

Fidel data problems found: 1,229 training lines and 591 test lines have a full
sentence as their label but show nothing, or only the page's ruled line. Before cleaning,
they made up most of the worst typed errors (each counts its whole label as missed).
`scripts/crop_lines.py clean` drops them; the test images are moved to
`data/fidel/test_crop_broken/` rather than deleted.

Smoke run, 14 Dec 2026: PP-OCRv5 server rec, 58k synthetic short lines, 4 epochs,
about 8 minutes on the L40.

| Test | Lines | CER | WER | Line acc |
| --- | --- | --- | --- | --- |
| Synthetic val (held out) | 2,000 | 1.21% | 4.07% | 91.3% |
| **Fidel typed test (full)** | 5,924 | **4.97%** | 12.01% | 22.7% |
| Fidel handwritten (400) | 400 | 60.5% | n/a | 0% (never trained on handwriting) |
| Fidel HDD (18th-century manuscripts) | 800 | ~100% | n/a | out of domain, see review |

For reference, the plan cites 4.05% CER on Fidel typed as the current public best.

Top Fidel typed errors: missed spaces (1,934), `:` read as `፡` (217, a label convention),
then rare letters ጼ ዒ ጯ ቩ ኼ ሿ ጰ ኆ ጇ ጬ confused with common look-alikes.
