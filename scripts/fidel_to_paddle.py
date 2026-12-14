"""Convert Fidel train labels to PaddleOCR label files for the long-line stage.

Keeps typed, handwritten and synthetic lines. Drops HDD (18th-century manuscripts,
out of domain), lines longer than --max-len, lines with characters outside the
dictionary, and missing images. Paths are written relative to the repo root, which
is the data_dir of the long stage.

    python scripts/fidel_to_paddle.py --csv data/fidel/train_labels.csv \
        --images data/fidel/train --out data/fidel/paddle --val 2000
"""
import argparse
import csv
import os
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEEP = {"typed", "handwritten", "synthetic"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dict", default=str(ROOT / "dict/amharic_dict_v1.txt"))
    ap.add_argument("--max-len", type=int, default=120)
    ap.add_argument("--val", type=int, default=2000)
    a = ap.parse_args()

    charset = set(Path(a.dict).read_text(encoding="utf-8").split("\n")) - {""}
    img_dir = Path(a.images).resolve()
    rel_base = os.path.relpath(img_dir, ROOT)
    kept, drop = [], Counter()
    oov = Counter()
    for r in csv.DictReader(open(a.csv, encoding="utf-8")):
        if r["type"] not in KEEP:
            drop["type " + r["type"]] += 1
            continue
        text = " ".join(r["line_text"].split())
        if not text:
            drop["empty"] += 1
            continue
        bad = [c for c in text if c != " " and c not in charset]
        if bad:
            oov.update(bad)
            drop["oov"] += 1
            continue
        if len(text) > a.max_len:
            drop["too long"] += 1
            continue
        if not (img_dir / r["image_filename"]).exists():
            drop["missing image"] += 1
            continue
        kept.append((f"{rel_base}/{r['image_filename']}", text, r["type"]))

    random.Random(0).shuffle(kept)
    val, train = kept[: a.val], kept[a.val:]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.txt", train), ("val.txt", val)):
        with open(out / name, "w", encoding="utf-8") as f:
            for p, t, _ in rows:
                f.write(f"{p}\t{t}\n")
    print(f"kept {len(kept)} ({Counter(t for *_, t in kept)}); train {len(train)}, val {len(val)}")
    print(f"dropped {dict(drop)}")
    if oov:
        print("top out-of-dictionary chars:", " ".join(f"{c!r}:{n}" for c, n in oov.most_common(15)))


if __name__ == "__main__":
    main()
