# Amharic OCR engine: training and implementation plan

Dec 14, 2026 · @Robel Fekadu

Build the engine as PaddleOCR detection plus your own Amharic recognition model, with TrOCR as a challenger, and use the Qwen model for text, labels and field extraction rather than as the OCR itself. A printed-text baseline is about 4 weeks of work and under $100 of GPU time; a paying pilot is about 16 weeks out, paced by partner documents and labelling.

## Decisions to make

1. **Where training runs:** share the Qwen box (pause Qwen during training runs) or rent a separate RTX 4090 class box for about $25 to $95 in total. This depends on the GPU type, which isn't confirmed yet.
2. **Which partner and document types come first:** the plan needs one partner's 2,000 to 5,000 pages by week 6, and two document types (for example IDs and invoices) for field extraction.
3. **Where real partner data is handled:** label and train on hardware in Ethiopia, or redact personal data before anything goes to vast.ai. The data law requires personal data collected in Ethiopia to stay on Ethiopian servers.
4. **Licenses for non-open data:** ask the ADOCR authors and buy the Power Geez or Visual Geez font licenses, or train only on open data (Fidel, Noto, Abyssinica) and accept a weaker match to real office documents.
5. **Pilot shape:** hosted API first (faster to ship, needs an Ethiopian host for personal data) or on-prem bundle first (what banks and government will ask for).

## The vast.ai GPU and the Qwen model

OCR training is small next to the Qwen model, so the real question is how much VRAM Qwen leaves free. The GPU type wasn't given, so this plan assumes the model is **Qwen3.5-35B-A3B** (a mixture-of-experts model with about 3B active parameters, Apache 2.0, accepts images) served with vLLM or llama.cpp. Run `nvidia-smi` on the box first to confirm.

Qwen3.5-35B-A3B needs about 22 GB at 4-bit, 36 GB at 8-bit and 72 GB at BF16 ([llmrun.dev](https://llmrun.dev/model/qwen-qwen3-5-35b-a3b)). The OCR jobs need roughly 8 to 16 GB each (my estimate: PP-OCRv5 recognition at batch 64 to 128, DB detection at batch 8 to 16, TrOCR-base in fp16). The TrOCR Tigrinya paper trained on an 8 GB card ([arXiv 2604.20813](https://arxiv.org/abs/2604.20813)).

| GPU on the box | Qwen as served | VRAM left | What to do |
| --- | --- | --- | --- |
| 24 GB (RTX 4090 / 3090) | 4-bit, \~22 GB | \~2 GB | Pause Qwen while training, or rent a second card |
| 32 GB (RTX 5090) | 4-bit, \~22 GB | \~10 GB | Small-batch recognition training only; pause Qwen for detection |
| 48 GB (A6000 / L40S) | 4-bit, \~22 GB | \~26 GB | Train and serve together |
| 80 GB (A100 / H100) | 8-bit, \~36 GB | \~44 GB | Train and serve together, room for TrOCR-large |

**How to share it**

- Cap Qwen's memory: vLLM `--gpu-memory-utilization 0.45` (or llama.cpp `-ngl` with fewer layers on GPU) so training gets a fixed slice.
- Split by time when VRAM is tight: Qwen generates text and labels by day, training runs overnight with Qwen stopped. Both phases are batch jobs, so nothing needs to run live at the same time.
- Keep data and checkpoints on the instance disk and copy them to R2 or S3 nightly. vast.ai bills storage while an instance is stopped and destroys data if credit runs out ([markaicode, Nov 2026](https://markaicode.com/pricing/vast-ai-pricing/)).
- Use an interruptible instance for training only if checkpoints save every few hundred steps; it is about half price but can be paused by a higher bid.

The cleanest setup is a second, cheap training box (an RTX 4090 runs $0.27 to $0.50 an hour on vast.ai) and leaving the Qwen box alone. That costs money, so it's listed as a decision at the top.

## How the Qwen model helps

Qwen is most useful around the OCR model, not as the OCR model. Its Amharic is unproven: Alibaba says Qwen3.5 covers 201 languages and dialects but doesn't list Amharic ([Qwen3.5 blog](https://www.alibabacloud.com/blog/qwen3-5-towards-native-multimodal-agents_602894?letter=b)), and AfroBench doesn't test Qwen at all ([AfroBench](https://arxiv.org/html/2311.07978v5)). So every job below starts with a one-day smoke test.

**Smoke test before relying on it**

1. Ask it for 100 Amharic sentences in five document styles. A native speaker marks each as fine, awkward or wrong.
2. Give its vision input 50 real scanned Amharic lines and measure character error rate (CER) against hand-typed truth.
3. Give it 50 lines of deliberately corrupted OCR output and count how many it fixes without inventing words.

| Job | What Qwen does | Use it if the smoke test shows |
| --- | --- | --- |
| Domain text for synthetic images | Writes invoice lines, letters, form fields, names, addresses, Ethiopian-calendar dates, Ge'ez numerals | 80%+ of sentences marked fine |
| Second-opinion labels | Reads crops with its vision input; where it disagrees with your OCR model, the line goes to a human | Vision CER under \~10% on printed lines |
| Post-OCR correction | Fixes look-alike glyphs (ሰ/ስ, ላ/ለ, አ/እ) from context, limited to small edits | Fixes more errors than it adds |
| Field extraction | Turns OCR text plus box positions into JSON for IDs, invoices and forms | Works on 20 sample documents per type |
| Test-case generation | Writes hard strings for the test set: rare letters, mixed Amharic and English, numbers | Always useful; truth comes from rendering, not Qwen |

**Rules for using it**

- Never train on Qwen's reading of a real scan without a human check. Its mistakes would become your model's mistakes.
- Filter generated text to characters in your Ge'ez dictionary and drop lines that are mostly Latin.
- Mix generated text with real text (news, laws, Wikipedia) at about 30/70 so the model doesn't learn Qwen's style.
- Cap correction edits: reject any change that alters more than about 15% of a line's characters.

Field extraction is the strongest long-term use. That is where the product value sits for banks and offices, and it's text-only, so it doesn't depend on Qwen reading Amharic images.

## Data

Public data gets you a working printed-text model; real partner scans decide whether it sells. Plan for about 1 to 2 million synthetic line images plus 20,000 to 50,000 real labelled lines.

**Public OCR datasets**

| Dataset | What it holds | License | Use |
| --- | --- | --- | --- |
| [Fidel](https://huggingface.co/datasets/Muller01/fidel-dataset) | 193,185 lines: 40,265 handwritten, 28,342 typed, 61,530 synthetic, 63,048 HDD | MIT | Main real benchmark and fine-tune set |
| [ADOCR](https://mdpi.com/2076-3417/10/3/1117) | 337,337 lines: 40,929 printed, 296,408 synthetic (Power Geez, Visual Geez fonts) | Not stated | Pretraining and printed test set; ask the authors before commercial use |
| [AHCR-238](https://neurips.cc/virtual/2026/180518) | 130,900 isolated handwritten characters, 250+ writers | Not stated | Optional, for a handwriting character head later |
| [Handwritten words (2022)](https://ar5iv.labs.arxiv.org/html/2202.12687) | 256,100 handwritten word images from 100 writers; download location not given | Not stated | Reference only |

**Text for rendering**

- [AfriBERTa Amharic corpus](https://huggingface.co/datasets/castorini/afriberta-corpus/tree/main/amharic): 76 MB of Amharic text, Apache 2.0.
- [rasyosef/amharic-sentences-corpus](https://huggingface.co/datasets/rasyosef/amharic-sentences-corpus/commits/main): 1 to 10 million sentences; license not shown, check the card.
- Qwen-generated domain text (forms, invoices, letters) once it passes the smoke test.
- Your own lists: Ethiopian names, kebele and woreda names, Ge'ez numerals, phone and TIN formats, Ethiopian-calendar dates.

**Fonts**

- [Noto Sans Ethiopic](https://fontsource.org/fonts/noto-sans-ethiopic/about) and Noto Serif Ethiopic: SIL Open Font License, variable weight and width.
- [Abyssinica SIL](https://github.com/dyacob/font-abyssinica): SIL Open Font License.
- Power Geez, Visual Geez and Nyala are what Ethiopian offices actually type in. Render them for training images only after confirming their license, because ADOCR shows they dominate real documents.

**Synthetic generator**

1. Start from [trdg](https://pypi.org/project/trdg/) (MIT, v1.9.0): it takes custom .ttf fonts and string lists, and adds skew, blur, distortion and image backgrounds. Ethiopic letters are precomposed Unicode, so plain rendering works without shaping.
2. Add augmentations that match Ethiopian paper: photocopy speckle, JPEG artefacts, low-DPI fax, stamps and signatures over text, phone-camera shadow and perspective, faded toner.
3. For detection, render whole pages: paragraphs, tables, form boxes and mixed Amharic and English, saving every line box as a label.
4. Check every label: only characters in the dictionary, and drop lines over 40 characters for recognition.

**Real scans**

1. Get a data-sharing agreement with each partner before any document leaves their office: purpose, retention, who can see it.
2. Collect 2,000 to 5,000 pages across five buckets: printed letters, forms, IDs, invoices and receipts, handwritten notes.
3. Redact names and ID numbers on the copy used for training, or keep that data on partner hardware.
4. Pre-label with your current model, then have 2 to 4 typists correct it in PPOCRLabel or Label Studio. Double-check 10% of lines.
5. Put the hardest 20% (lowest confidence, or where Qwen disagrees) first in the queue.

**Licensing summary**

Safe for a commercial model: Fidel, AfriBERTa, Noto, Abyssinica, trdg. Need written permission first: ADOCR, AHCR-238, commercial fonts, any partner scans.

## Training

Train two models with PaddleOCR (detection, then recognition) and one TrOCR model as the challenger. Recognition is where the new work is; detection mostly needs a fine-tune.

**Character dictionary**

- One character per line: the Ethiopic block U+1200 to U+137F that Amharic uses, Ge'ez punctuation (። ፣ ፤ ፡), Ge'ez numerals, 0 to 9, Latin A to Z and a to z, and common symbols. Expect 330 to 360 entries; a 2026 Fidel model used 354 ([NeurIPS 2026](https://neurips.cc/virtual/2026/157933)).
- Freeze this file early. Changing it later means retraining the recognition head.

**Detection (PP-OCRv5 server det)**

- Start from the pretrained PP-OCRv5 detection weights; text-line detection carries across scripts far better than recognition does.
- Fine-tune on about 1,000 synthetic Amharic pages plus 300 to 500 real partner pages with line boxes.
- Label format: one line per image, `path<TAB>[{"transcription": "...", "points": [[x1,y1],...]}]`.
- Run with `tools/train.py -c configs/det/...` as in the [detection guide](https://www.github.com/PaddlePaddle/PaddleOCR/blob/main/doc/doc_en/detection_en.md).

**Recognition (PP-OCRv5 server rec)**

- Config `configs/rec/PP-OCRv5/PP-OCRv5_server_rec.yml`, starting from `PP-OCRv5_server_rec_pretrained.pdparams` ([PaddleOCR docs](http://www.paddleocr.ai/main/en/version3.x/module_usage/text_recognition.html)). The backbone loads; the output head is rebuilt for your dictionary.
- Set `Global.character_dict_path` to your Ge'ez file, `use_space_char: true`, `max_text_length: 40`, image shape 48 x 320.
- Label format: `path<TAB>text`, one line per image.
- Train in three stages:
  1. Synthetic only, 1 to 2 million lines, until validation CER flattens.
  2. Mix in Fidel and ADOCR real lines (about 1 real to 3 synthetic).
  3. Fine-tune on partner scans, keeping 20% synthetic so it doesn't forget.
- Train a mobile version (`PP-OCRv5_mobile_rec`, 16 MB) the same way for CPU-only deployments.
- PP-OCRv6 small and medium recognition models are now listed; switch once their training configs are documented.

**TrOCR challenger**

- Follow the Tigrinya recipe ([arXiv 2604.20813](https://arxiv.org/abs/2604.20813)): TrOCR-Printed, tokenizer extended with the Ge'ez characters, plus word-aware loss weighting. That weighting cut CER about 100-fold over vocabulary extension alone. The authors say code and weights are public.
- Its 0.22% CER was measured on synthetic test images only. Expect real scans to be much worse until you fine-tune on them.
- TrOCR is slower at inference (an autoregressive decoder). Keep it if it wins on handwriting or degraded scans; otherwise PaddleOCR ships.

**Training compute (my estimates, single RTX 4090 class GPU)**

| Job | GPU-hours |
| --- | --- |
| Detection fine-tune | 5 to 10 |
| Recognition, server, all three stages | 25 to 50 |
| Recognition, mobile | 10 to 20 |
| TrOCR challenger | 5 to 15 |
| Reruns and tuning (x2 buffer) | 45 to 95 |

## Evaluation

The model is good enough to sell when it beats Tesseract and Google Cloud Vision on your partners' own documents, not on public test sets. Freeze the test sets before training starts and never train on them.

**Metrics**

- Character error rate (CER): edit distance divided by characters, per line. The main number.
- Word error rate (WER): same at word level; matters for search and extraction.
- Line accuracy: share of lines with zero errors.
- Field accuracy: share of fields (name, ID number, date, amount) extracted exactly right. This is what customers feel.
- Speed: pages per second on CPU and on GPU.

**Test sets and targets for version 1**

| Test set | Source | Size | Current public best | Target CER |
| --- | --- | --- | --- | --- |
| Printed, clean | ADOCR printed test | 2,907 lines | 1.59% ([ADOCR](https://mdpi.com/2076-3417/10/3/1117)) | under 1% |
| Typed | Fidel test | typed subset | 4.05% ([NeurIPS 2026](https://neurips.cc/virtual/2026/157933)) | under 3% |
| Handwritten | Fidel test, held-out writers | handwritten subset | 17.41% (same paper) | under 15% |
| Partner scans | Your collection, held out | 300 to 500 pages | none yet | under 3% |
| IDs and forms | Your collection, per field | 200 documents | none yet | 95% field accuracy |

**Baselines to beat**

- Tesseract's Amharic model (`tesseract-ocr-amh`, [Debian package](https://packages-pkgmirror-csail.debian.org/bg/sid/tesseract-ocr-amh)): free and on-prem, the obvious alternative for buyers.
- Google Cloud Vision: lists Amharic only as experimental and "not yet regularly evaluated" ([Google docs](https://docs.cloud.google.com/vision/docs/languages)). Running your partner test set through it gives a strong sales comparison.
- Qwen3.5's vision input, from the smoke test.

**Error review**

Print a confusion list after each run. The Fidel paper found 66% of handwriting errors were look-alike substitutions such as ሰ/ስ and ደ/ዳ; those pairs should drive extra synthetic data and the post-correction step.

## Implementation

Ship one Docker image with a FastAPI service that runs on CPU by default, with a GPU variant for volume. The same image serves your hosted API and partner on-prem installs.

**Request pipeline**

1. Upload: PDF, JPEG, PNG or TIFF. Split PDFs into pages at 300 DPI.
2. Clean up: fix rotation and skew, crop page borders.
3. Detect text lines (PP-OCRv5 det).
4. Read each line (your Amharic recognition model), batched.
5. Optional correction pass for low-confidence lines (Qwen, or a smaller model on-prem).
6. Optional field extraction for known document types (IDs, invoices, forms) into JSON.
7. Return JSON with text, boxes and confidence, plus a searchable PDF with a text layer.

**Runtime**

- Export trained weights with `tools/export_model.py`, then convert with paddle2onnx for ONNX Runtime. OCR models must use dynamic shapes; NRTR heads can't convert, which is fine because only the CTC branch runs at inference ([paddle2onnx guide](https://paddlepaddle.github.io/PaddleOCR/main/en/infer_deploy/paddle2onnx.html)).
- PaddleOCR already runs ONNX models with `engine="onnxruntime"` ([PP-OCRv5 ONNX card](https://huggingface.co/PaddlePaddle/PP-OCRv5_server_rec_onnx)), so the service code stays small.
- Speed per text line from the PaddleOCR docs: server recognition 31 ms on CPU, 8 ms on GPU; mobile 5 to 21 ms on CPU ([PaddleOCR docs](http://www.paddleocr.ai/main/en/version3.x/module_usage/text_recognition.html)). A 40-line page is roughly 1 to 1.5 s on CPU with the server model and well under 1 s with mobile.
- Rule of thumb: CPU for partners under about 5,000 pages a day; one 16 to 24 GB GPU above that.

**Hosted API**

- Endpoints: `POST /v1/ocr` (sync, up to 5 pages), `POST /v1/jobs` (async, large PDFs) with webhook, `GET /v1/jobs/{id}`.
- API keys per customer, usage metered per page, billing and top-ups through Chapa.
- Queue with Redis; workers scale on queue length.
- Delete uploads after 24 hours by default; customers can opt in to keep them.

**On-prem for partners**

- Ethiopia's Personal Data Protection Proclamation 1321/2024 (in force 24 July 2024) requires personal data collected in Ethiopia to be stored on servers in Ethiopia ([Digital Policy Alert](https://digitalpolicyalert.org/change/12100-data-localisation-requirements-in-personal-data-protection-proclamation-proclamation-no-13212024)). Banks and government will want on-prem or an Ethiopian data centre, not your vast.ai box.
- Ship an offline bundle: Docker images, model files, a signed license file that checks page limits without calling home.
- Minimum box: 8 CPU cores, 16 GB RAM. Field extraction on-prem needs a small LLM (a 4B to 9B Qwen3.5 model on one 16 to 24 GB GPU), since the 35B model is too heavy for most partner servers.
- Updates: signed image tags; the partner pulls them on their schedule.

**Keep training data off the serving path**

vast.ai is fine for training on public and synthetic data. Real partner scans containing personal data should be labelled and trained on hardware in Ethiopia, or redacted first.

## Rollout, costs and pricing

A paying pilot is about 16 weeks away if partner data arrives by week 6. Compute is cheap; labelling and partner data are the real cost and the real schedule risk.

&#91;embedded content: rollout · 5 phases, 4 gates, about 16 weeks to a pilot\]

Each gate is a stop-or-go check. Missing the printed gate means fixing data, not adding phases.

**Cost estimate to a pilot**

| Item | Amount | Cost |
| --- | --- | --- |
| Training GPU (RTX 4090 class at $0.27 to $0.50 an hour, [Nov 2026](https://markaicode.com/pricing/vast-ai-pricing/)) | 90 to 190 GPU-hours | about $25 to $95 |
| Qwen text and label work | Runs on the box you already rent | no extra |
| Storage and transfer on vast.ai | 200 to 500 GB of images and checkpoints | set by each host; check the offer |
| Labelling | 30,000 real lines at about 1,000 to 1,500 corrected lines per typist-day | 20 to 30 typist-days, plus 10% for double checks |
| Pilot hosting | One CPU server, 8 cores, 16 GB RAM | your choice of host in Ethiopia |

GPU-hours and typing speed are my estimates. Expect the first two training runs to be wasted while you tune; the buffer in the training table covers that.

**Pricing ideas**

Google Cloud Vision charges $1.50 per 1,000 pages after a free 1,000 a month, and $0.60 above 5 million ([Google pricing](https://cloud.google.com/vision/docs/pricing?hl=es)), but it lists Amharic as experimental and keeps data outside Ethiopia. You compete on accuracy and data staying in the country, not on price.

- **Developer API:** free for the first 500 pages a month, then a per-page price in birr through Chapa. Plain text at a low rate; field extraction at 3 to 5 times that.
- **Monthly plans:** fixed page bundles for offices and banks, with rollover.
- **On-prem license:** yearly fee by pages per year plus support, sold through partners who handle procurement.
- **Digitization projects:** per-page pricing for archive jobs (court records, land records, university files), with a scanning partner doing the physical work.
- **Model accuracy report:** give each pilot a free test on 100 of their own pages against Google and Tesseract. That report is the sales pitch.

## Sources

- [Qwen3.5-35B-A3B hardware estimates](https://llmrun.dev/model/qwen-qwen3-5-35b-a3b), llmrun.dev
- [Qwen3.5 launch post](https://www.alibabacloud.com/blog/qwen3-5-towards-native-multimodal-agents_602894?letter=b), Alibaba Cloud
- [AfroBench](https://arxiv.org/html/2311.07978v5), arXiv
- [PaddleOCR-VL-1.6 discussion on Amharic](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6/discussions/2), Hugging Face
- [PaddleOCR text recognition module](http://www.paddleocr.ai/main/en/version3.x/module_usage/text_recognition.html), PaddleOCR docs
- [PaddleOCR detection training](https://www.github.com/PaddlePaddle/PaddleOCR/blob/main/doc/doc_en/detection_en.md), GitHub
- [paddle2onnx guide](https://paddlepaddle.github.io/PaddleOCR/main/en/infer_deploy/paddle2onnx.html), PaddleOCR docs
- [PP-OCRv5 server rec ONNX](https://huggingface.co/PaddlePaddle/PP-OCRv5_server_rec_onnx), Hugging Face
- [Adapting TrOCR for printed Tigrinya](https://arxiv.org/abs/2604.20813), arXiv 2604.20813
- [Compact Amharic OCR on Fidel](https://neurips.cc/virtual/2026/157933), NeurIPS 2026
- [AHCR-238](https://neurips.cc/virtual/2026/180518), NeurIPS 2026
- [Fidel dataset](https://huggingface.co/datasets/Muller01/fidel-dataset), Hugging Face
- [Amharic OCR: An End-to-End Learning (ADOCR)](https://mdpi.com/2076-3417/10/3/1117), Applied Sciences
- [Improving Amharic handwritten word recognition](https://ar5iv.labs.arxiv.org/html/2202.12687), arXiv 2202.12687
- [AfriBERTa Amharic corpus](https://huggingface.co/datasets/castorini/afriberta-corpus/tree/main/amharic), Hugging Face
- [Amharic sentences corpus](https://huggingface.co/datasets/rasyosef/amharic-sentences-corpus/commits/main), Hugging Face
- [Noto Sans Ethiopic](https://fontsource.org/fonts/noto-sans-ethiopic/about), Fontsource
- [Abyssinica SIL](https://github.com/dyacob/font-abyssinica), GitHub
- [trdg](https://pypi.org/project/trdg/), PyPI
- [Tesseract Amharic data package](https://packages-pkgmirror-csail.debian.org/bg/sid/tesseract-ocr-amh), Debian
- [Cloud Vision supported languages](https://docs.cloud.google.com/vision/docs/languages) and [Cloud Vision pricing](https://cloud.google.com/vision/docs/pricing?hl=es), Google
- [vast.ai pricing, November 2026](https://markaicode.com/pricing/vast-ai-pricing/), markaicode
- [Ethiopia data localisation rule](https://digitalpolicyalert.org/change/12100-data-localisation-requirements-in-personal-data-protection-proclamation-proclamation-no-13212024), Digital Policy Alert
