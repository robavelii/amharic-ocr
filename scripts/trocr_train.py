"""TrOCR challenger: fine-tune microsoft/trocr-base-printed for Amharic short lines.

Differences from the plan's Tigrinya recipe (arXiv 2604.20813), stated plainly:
  - Vocabulary: the decoder's byte-level BPE would split each Ethiopic letter into 3
    unseen byte tokens, so the output vocabulary is REPLACED by a character vocabulary
    built from dict/amharic_dict_v1.txt (plus space and specials). Decoder embeddings and
    output layer are resized; the transformer layers keep their pretrained weights.
  - Word-aware loss weighting is NOT implemented: its exact form isn't verified here.
  - Short lines only (<= 25 chars, the s1 data): TrOCR squeezes every line into a
    384x384 square, so long document lines are out of its reach.

Training stops at --max-hours (hard budget) or --epochs, evaluating every --eval-every
steps on held-out lines and keeping the best CER as runs/trocr/best_accuracy.*.

    python scripts/trocr_train.py --train out/synth_v1/train.txt --data-dir out/synth_v1 \
        --val out/synth_v1/val.txt --out runs/trocr --max-hours 4

    python scripts/trocr_train.py --eval-only --out runs/trocr --labels <file> --data-dir <dir>
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from PIL import Image
from rapidfuzz.distance import Levenshtein
from safetensors.torch import load_model, save_model
from torch.utils.data import DataLoader, Dataset
from transformers import VisionEncoderDecoderModel

ROOT = Path(__file__).resolve().parent.parent
PAD, BOS, EOS = 0, 1, 2


def build_vocab(dict_path):
    chars = [c for c in Path(dict_path).read_text(encoding="utf-8").split("\n") if c]
    itos = ["<pad>", "<s>", "</s>", " "] + chars
    return itos, {c: i for i, c in enumerate(itos)}


def norm(s):
    return " ".join(s.split())


def to_tensor(img, size=384):
    im = img.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
    t = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8).view(size, size, 3)
    return (t.permute(2, 0, 1).float() / 255.0 - 0.5) / 0.5


class Lines(Dataset):
    def __init__(self, label_file, data_dir, stoi, max_len, limit=0):
        self.rows, self.dir, self.stoi = [], Path(data_dir), stoi
        for line in open(label_file, encoding="utf-8"):
            p, t = line.rstrip("\n").split("\t", 1)
            t = norm(t)
            if t and len(t) <= max_len and all(c in stoi for c in t):
                self.rows.append((p, t))
            if limit and len(self.rows) >= limit:
                break

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        p, t = self.rows[i]
        return to_tensor(Image.open(self.dir / p)), [BOS] + [self.stoi[c] for c in t] + [EOS], t


def collate(batch):
    imgs = torch.stack([b[0] for b in batch])
    L = max(len(b[1]) for b in batch)
    ids = torch.full((len(batch), L), PAD, dtype=torch.long)
    for k, b in enumerate(batch):
        ids[k, : len(b[1])] = torch.tensor(b[1])
    return imgs, ids, [b[2] for b in batch]


def make_model(vocab_size, base):
    m = VisionEncoderDecoderModel.from_pretrained(base)
    m.decoder.resize_token_embeddings(vocab_size)
    for cfg in (m.config, m.decoder.config):
        cfg.pad_token_id, cfg.bos_token_id, cfg.eos_token_id = PAD, BOS, EOS
        cfg.decoder_start_token_id = BOS
        cfg.vocab_size = vocab_size
    m.config.decoder.vocab_size = vocab_size
    m.generation_config.pad_token_id = PAD
    m.generation_config.eos_token_id = EOS
    m.generation_config.decoder_start_token_id = BOS
    m.generation_config.bos_token_id = BOS
    return m


@torch.no_grad()
def evaluate(model, loader, itos, max_len, device, limit_batches=0):
    model.eval()
    ed = chars = exact = n = 0
    rows = []
    for bi, (imgs, _, texts) in enumerate(loader):
        if limit_batches and bi >= limit_batches:
            break
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(pixel_values=imgs.to(device), max_new_tokens=max_len + 2, num_beams=1,
                                 decoder_start_token_id=BOS, eos_token_id=EOS, pad_token_id=PAD)
        for seq, gt in zip(out.tolist(), texts):
            hyp = norm("".join(itos[i] for i in seq if i > EOS))
            ed += Levenshtein.distance(gt, hyp)
            chars += len(gt)
            exact += gt == hyp
            n += 1
            rows.append((gt, hyp))
    model.train()
    return ed / max(1, chars), exact / max(1, n), n, rows


def save(model, itos, out, name, meta):
    out.mkdir(parents=True, exist_ok=True)
    save_model(model, str(out / f"{name}.safetensors"))  # handles the tied embedding/output weights
    (out / f"{name}.json").write_text(json.dumps({"itos": itos, **meta}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="microsoft/trocr-base-printed")
    ap.add_argument("--dict", default=str(ROOT / "dict/amharic_dict_v1.txt"))
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=25)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-hours", type=float, default=4)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--labels", help="eval-only: label file (relpath<TAB>text) under --data-dir")
    ap.add_argument("--report", help="eval-only: write per-line truth/pred TSV here")
    a = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    device = "cuda"
    out = Path(a.out)
    itos, stoi = build_vocab(a.dict)
    model = make_model(len(itos), a.base)

    if a.eval_only:
        load_model(model, str(out / "best_accuracy.safetensors"))
        model.to(device)
        ds = Lines(a.labels, a.data_dir, stoi, a.max_len)
        dl = DataLoader(ds, batch_size=64, num_workers=8, collate_fn=collate)
        cer, acc, n, rows = evaluate(model, dl, itos, a.max_len, device)
        print(f"trocr  lines {n}  CER {cer:.2%}  line acc {acc:.1%}  ({a.labels})")
        if a.report:
            with open(a.report, "w", encoding="utf-8") as f:
                f.write("truth\tpred\n" + "".join(f"{g}\t{h}\n" for g, h in rows))
        return

    model.to(device)
    train_sets = [Lines(f, a.data_dir, stoi, a.max_len) for f in a.train]
    ds = torch.utils.data.ConcatDataset(train_sets)
    val = Lines(a.val, a.data_dir, stoi, a.max_len, limit=1000)
    print(f"vocab {len(itos)}, train {len(ds)} lines, val {len(val)}", flush=True)
    dl = DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, collate_fn=collate,
                    drop_last=True, persistent_workers=True, prefetch_factor=4)
    vl = DataLoader(val, batch_size=64, num_workers=4, collate_fn=collate)

    total = a.epochs * len(dl)
    if a.max_steps:
        total = min(total, a.max_steps)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warm = min(1000, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    start, step, best = time.time(), 0, float("inf")
    meta = {"base": a.base, "max_len": a.max_len, "image_size": 384}
    model.train()
    done = False
    for ep in range(a.epochs):
        for imgs, ids, _ in dl:
            imgs, ids = imgs.to(device, non_blocking=True), ids.to(device, non_blocking=True)
            labels = ids[:, 1:].clone()
            labels[labels == PAD] = -100
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(pixel_values=imgs, decoder_input_ids=ids[:, :-1], labels=labels).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            hours = (time.time() - start) / 3600
            if step % 50 == 0:
                print(f"epoch {ep + 1}/{a.epochs} step {step}/{total} loss {loss.item():.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {step * a.bs / (time.time() - start):.0f} lines/s "
                      f"{hours:.2f}h", flush=True)
            last = step >= total or hours >= a.max_hours
            if step % a.eval_every == 0 or last:
                cer, acc, n, _ = evaluate(model, vl, itos, a.max_len, device)
                print(f"eval step {step}: CER {cer:.2%}  line acc {acc:.1%}  (n={n})", flush=True)
                save(model, itos, out, "latest", {**meta, "step": step, "cer": cer})
                if cer < best:
                    best = cer
                    save(model, itos, out, "best_accuracy", {**meta, "step": step, "cer": cer})
                    print(f"  new best CER {cer:.2%}", flush=True)
            if last:
                done = True
                break
        if done:
            break
    print(f"finished at step {step}, best val CER {best:.2%}", flush=True)


if __name__ == "__main__":
    main()
