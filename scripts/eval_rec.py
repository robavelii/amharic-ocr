"""Score a recognition checkpoint on line images at their native aspect ratio
(height 48, width as the line needs), the way the inference pipeline reads them.
PaddleOCR's own eval squashes every line into the training width, which hides
how a model does on long document lines.

    python scripts/eval_rec.py -c configs/rec_s1.yml --model runs/s1/best_accuracy \
        --fidel data/fidel/test_labels.csv --images data/fidel/test --types typed hdd_18 \
        --limit 500 --out runs/s1/eval_fidel.tsv

    python scripts/eval_rec.py -c ... --model ... --labels out/x/val.txt --images out/x

Reports CER (edit distance / reference characters), WER and line accuracy per
type. Whitespace is collapsed on both sides before scoring.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party/PaddleOCR"))

import paddle  # noqa: E402
from ppocr.modeling.architectures import build_model  # noqa: E402
from ppocr.postprocess import build_post_process  # noqa: E402
from ppocr.utils.save_load import load_model  # noqa: E402


PUNCT = set("።፣፤፥፦፧፡,.;:!?()[]{}«»\"'“”‘’/-–—")


def norm(s):
    return " ".join(s.split())


def loose(s):
    """Drop spaces next to punctuation: Fidel labels are tokenised ("9 , 2009") but the
    images aren't always spaced that way, so strict CER over-counts those gaps."""
    out = []
    for i, c in enumerate(s):
        if c == " " and ((i and s[i - 1] in PUNCT) or (i + 1 < len(s) and s[i + 1] in PUNCT)):
            continue
        out.append(c)
    return "".join(out)


def load(cfg_path, model_path):
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    cfg["Global"]["pretrained_model"] = None
    cfg["Global"]["checkpoints"] = model_path
    post = build_post_process(cfg["PostProcess"], cfg["Global"])
    n = len(post.character)
    cfg["Architecture"]["Head"]["out_channels_list"] = {
        "CTCLabelDecode": n, "SARLabelDecode": n + 2, "NRTRLabelDecode": n + 3}
    model = build_model(cfg["Architecture"])
    load_model(cfg, model)
    model.eval()
    return model, post, set(post.character)


def prep(path, max_w):
    im = Image.open(path).convert("RGB")
    w = max(16, min(max_w, round(im.width * 48 / im.height)))
    a = np.asarray(im.resize((w, 48), Image.Resampling.BILINEAR), dtype=np.float32)[:, :, ::-1]  # BGR
    return ((a / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--model", required=True, help="checkpoint prefix, e.g. runs/x/best_accuracy")
    ap.add_argument("--images", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--fidel", help="Fidel *_labels.csv")
    src.add_argument("--labels", help="PaddleOCR label file: relpath<TAB>text")
    ap.add_argument("--types", nargs="*", help="Fidel types to keep")
    ap.add_argument("--limit", type=int, default=0, help="max lines per type (0 = all)")
    ap.add_argument("--max-width", type=int, default=3200)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--out")
    a = ap.parse_args()

    rows = []
    if a.fidel:
        for r in csv.DictReader(open(a.fidel, encoding="utf-8")):
            if a.types and r["type"] not in a.types:
                continue
            rows.append((r["image_filename"], norm(r["line_text"]), r["type"]))
    else:
        for line in open(a.labels, encoding="utf-8"):
            p, t = line.rstrip("\n").split("\t", 1)
            rows.append((p, norm(t), "all"))
    if a.limit:
        per = defaultdict(list)
        for r in rows:
            per[r[2]].append(r)
        rows = [r for v in per.values() for r in v[: a.limit]]
    def find(name):  # crops are saved as .jpg (scripts/crop_lines.py)
        for cand in (name, str(Path(name).with_suffix(".jpg"))):
            if (Path(a.images) / cand).exists():
                return cand
        return None
    n_all = len(rows)
    rows = [(f, t, ty) for f, t, ty in ((find(r[0]), r[1], r[2]) for r in rows) if f]
    if len(rows) < n_all:
        print(f"note: {n_all - len(rows)} of {n_all} lines have no image under {a.images}; skipped")

    model, post, charset = load(a.config, a.model)
    imgs = [(r, prep(Path(a.images) / r[0], a.max_width)) for r in rows]
    imgs.sort(key=lambda x: x[1].shape[2])

    stats = defaultdict(lambda: defaultdict(float))
    out_rows = []
    with paddle.no_grad():
        for i in range(0, len(imgs), a.bs):
            batch = imgs[i:i + a.bs]
            W = max(x[1].shape[2] for x in batch)
            arr = np.zeros((len(batch), 3, 48, W), np.float32)
            for k, (_, x) in enumerate(batch):
                arr[k, :, :, : x.shape[2]] = x
            preds = model(paddle.to_tensor(arr))
            if isinstance(preds, dict):
                preds = preds.get("ctc", preds)
            texts = post(preds.numpy() if hasattr(preds, "numpy") else preds)
            for (r, _), (hyp, conf) in zip(batch, texts):
                hyp = norm(hyp)
                gt = r[1]
                s = stats[r[2]]
                s["lines"] += 1
                s["chars"] += len(gt)
                s["cer_ed"] += Levenshtein.distance(gt, hyp)
                lg = loose(gt)
                s["lchars"] += len(lg)
                s["lcer_ed"] += Levenshtein.distance(lg, loose(hyp))
                gw, hw = gt.split(), hyp.split()
                s["words"] += len(gw)
                s["wer_ed"] += Levenshtein.distance(gw, hw)
                s["exact"] += gt == hyp
                s["oov"] += sum(c not in charset and c != " " for c in gt)
                out_rows.append((r[0], r[2], gt, hyp, f"{conf:.3f}"))

    print(f"{'type':14s} {'lines':>6s} {'CER':>7s} {'CERloose':>8s} {'WER':>7s} {'line acc':>8s} {'OOV chars':>9s}")
    tot = defaultdict(float)
    for t, s in sorted(stats.items()):
        for k, v in s.items():
            tot[k] += v
        print(f"{t:14s} {int(s['lines']):6d} {s['cer_ed'] / max(1, s['chars']):7.2%} {s['lcer_ed'] / max(1, s['lchars']):8.2%} "
              f"{s['wer_ed'] / max(1, s['words']):7.2%} {s['exact'] / s['lines']:8.1%} {int(s['oov']):9d}")
    if len(stats) > 1:
        print(f"{'all':14s} {int(tot['lines']):6d} {tot['cer_ed'] / tot['chars']:7.2%} {tot['lcer_ed'] / tot['lchars']:8.2%} "
              f"{tot['wer_ed'] / tot['words']:7.2%} {tot['exact'] / tot['lines']:8.1%} {int(tot['oov']):9d}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write("image\ttype\ttruth\tpred\tconf\n")
            for r in out_rows:
                f.write("\t".join(r) + "\n")
        print(f"per-line results: {a.out}")


if __name__ == "__main__":
    main()
