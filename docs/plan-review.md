# Plan review (14 Dec 2026)

Review of [plan.md](plan.md), checked against the GPU box, the real datasets and the
PaddleOCR source. The overall shape holds: PaddleOCR det + an Amharic rec model,
TrOCR as challenger, Qwen around the OCR rather than as the OCR. The changes below
are what the plan gets wrong or leaves out.

## Must change

1. **The 40-character cap and the 48x320 input don't fit the data.**
   - PP-OCRv5 server rec (PPHGNetV2_B4) emits width/8 CTC time steps: 320 px gives 40 steps
     (measured on the box). CTC needs clearly more steps than characters, which is why the
     stock config uses `max_text_length: 25`. At 40 characters per 40 steps, any line with a
     repeated letter can't be decoded.
   - Fidel is sentence-level. Lines of 40 characters or fewer make up only **8% of typed,
     9% of handwritten and 19% of synthetic** train lines, and only 2 to 11% of the typed,
     handwritten and synthetic test sets. PaddleOCR silently drops labels longer than
     `max_text_length`, so the plan as written would train on HDD and almost nothing else,
     and couldn't be scored on the Fidel typed or handwritten tests.
   - Fidel typed lines are about **1,750 px wide at 48 px height**, which is about 85 characters.
   - **Fix:** two stages of input width.
     `s1` = 48x320, at most 25 characters per line, synthetic short lines (fast, standard).
     `long` = 48x1920 (240 steps), at most 120 characters, Fidel plus long synthetic lines.
     Score on line images at their native aspect ratio (`scripts/eval_rec.py`), not with
     PaddleOCR's eval, which squashes every line to the training width.
   - The "drop lines over 40 characters" rule in the synthetic generator goes away. The
     generator now takes `--max-len` to match the stage.

2. **The GPU box isn't what the plan assumes.**
   - It runs **Qwen3-VL-30B-A3B-Instruct-FP8** on one **L40 (46 GB)**, not Qwen3.5-35B-A3B.
     vLLM is started with `--gpu-memory-utilization 0.92`, so it would take the whole card.
   - vLLM is **not running now**: the GPU sits at 0 MiB, so training has the whole card.
     Caveat: if the instance restarts, `onstart.sh` relaunches vLLM at 92% and training will
     run out of memory. Check with `scripts/box.sh gpu` before a long run.
   - For running both at once later: rec training at batch 128 uses about 15 GB, so cap
     vLLM at about 0.6 (about 27 GB) and both fit. FP8 weights are about 30 GB, so check
     that the KV cache still fits at that cap.

3. **Credit, not GPU price, is the limit right now.** The account has about **$12.70**,
   and the box costs **$0.51 an hour** (storage is about $0.05 of that: $0.33 per GB-month for 100 GB, still billed while stopped), about 24 hours left.
   vast.ai destroys instance data when credit runs out. Top up before any multi-hour run,
   and pull checkpoints off the box (`scripts/box.sh pull`) after each stage.

4. **The box is in Vietnam.** That's fine for public and synthetic data. Under
   Proclamation 1321/2024, partner scans with personal data can't go there at all, so
   decision 3 in the plan stands, with no exceptions.

5. **trdg is unusable as is.** It calls `ImageFont.getsize`, which was removed in Pillow 10.
   The repo has its own renderer (`synth/render_lines.py`) with the same features plus the
   office-paper augmentations the plan listed, a check that each font actually covers the
   line, and a contrast floor.

## Should change

- **Storage estimate is about 20x too high.** 60k rendered lines take 331 MB, so 2M lines
  are about 11 GB. With Fidel unpacked (about 16 GB), everything fits in the box's 100 GB
  disk alongside the Qwen weights (30 GB).
- **The dictionary has 468 entries, not 330 to 360.** The Ethiopic block alone has 355
  assigned non-combining code points, plus 113 Latin letters, digits and symbols. That's
  fine for the head size; just don't plan around 354.
- **PP-OCRv6 training configs are already in the repo** (`configs/rec/PP-OCRv6/` tiny,
  small and medium). Train PP-OCRv6 medium as a second candidate after the v5 server
  baseline, rather than waiting.
- **Throughput:** v5 server rec trains at about 480 lines/s on the L40 at 48x320, so a 1M-line
  epoch takes about 35 minutes. Stage 1 (2M lines, about 8 epochs) is about 9 to 10 hours,
  or about $5. The plan's GPU-hour table is in the right range.
- **The box's Python is 3.14**, and PaddlePaddle has no wheels for it. The repo uses a
  Python 3.12 venv (paddle 3.4.0, CUDA 12.9). This is handled in `scripts/remote_setup.sh`.
- **Fidel test set details:** 23,686 labelled lines (one image missing), and the test
  folders also contain unlabelled images, so always iterate from the CSV. Test types are
  `typed`, `handwritten`, `synthetic`, `hdd_18` and `hdd_rand`. "Typed" here means Fidel's
  scanned typed pages, so it's the closest public match to office documents.

## Fine as written

Licensing split, the Qwen smoke test before relying on it, the 30/70 generated-to-real text
mix, freezing test sets, the confusion-pair review, the ONNX and CPU serving path, the
on-prem bundle, and the pricing angle (accuracy plus data staying in-country, not price).

## Status after day 1

| Step | State |
| --- | --- |
| Project repo `~/dev-stuff/amharic-ocr` | done, not committed |
| Dictionary v1 (468 entries, frozen) | done |
| Renderer with augmentations | done, 60k smoke lines rendered |
| Box env: py3.12 venv, paddle 3.4.0 GPU, PaddleOCR main | done |
| Fonts: Noto Sans/Serif Ethiopic (20 static cuts), Abyssinica SIL | on the box |
| Text: AfriBERTa Amharic, 525k unique lines | on the box |
| Fidel test (unpacked) | on the box; train split (11.5 GB) not fetched yet |
| PP-OCRv5 server rec pretrained weights | on the box |
| Smoke training (58k synthetic lines, 4 epochs, 8 min) | **4.97% CER on the full Fidel typed test** |

## What the smoke run says about next steps

- The stack works end to end and the transfer from the Chinese/Latin pretrained backbone is
  strong: 4.97% CER on Fidel typed (plan's public best: 4.05%) from 58k short synthetic lines.
- **Spaces are the biggest error.** The model learned on short lines with few spaces. Render
  multi-word lines and add the `long` stage.
- **Rare letters need boosting.** ጼ ዒ ጯ ቩ ኼ ሿ ጰ ኆ ጇ ጬ are the most-confused letters; news
  text barely contains them. Add a rare-letter sampler (words containing low-frequency
  syllables, plus random syllable strings) at about 10% of synthetic lines.
- **Drop Fidel HDD from v1.** It's binarised 18th-century Ge'ez manuscripts (`hdd_18`,
  `hdd_rand`), so it doesn't match office documents and would pull the model the wrong way.
  The plan counts its 63k lines as a resource; for this product they aren't.
- **Fidel labels are tokenised** (spaces around punctuation, `:` for `፡` in places).
  Report strict and loose CER, and expect a floor from label conventions on that test set.
