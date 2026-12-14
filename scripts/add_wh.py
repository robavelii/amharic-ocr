"""Append image width and height to a PaddleOCR label file, for `ds_width: true` training
(batches grouped by aspect ratio, so long-line stages don't pad short lines with ~1600 px of
grey, which wrecked BatchNorm statistics in the first long run).

    python scripts/add_wh.py --data-dir . out/synth_long/train.txt ...   # writes *_wh.txt
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

DATA_DIR = Path(".")


def size(line):
    p = line.split("\t", 1)[0]
    try:
        with Image.open(DATA_DIR / p) as im:  # reads the header only
            w, h = im.size
        return f"{line}\t{w}\t{h}"
    except Exception:
        return None


def main():
    global DATA_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    DATA_DIR = Path(a.data_dir)
    for f in a.files:
        out = Path(f).with_name(Path(f).stem + "_wh.txt")
        lines = [l.rstrip("\n") for l in open(f, encoding="utf-8") if l.strip()]
        with Pool(a.workers) as pool:
            rows = pool.map(size, lines, chunksize=2000)
        kept = [r for r in rows if r]
        out.write_text("".join(r + "\n" for r in kept), encoding="utf-8")
        print(f"{out}: {len(kept)} lines ({len(lines) - len(kept)} unreadable dropped)", file=sys.stderr)


if __name__ == "__main__":
    main()
