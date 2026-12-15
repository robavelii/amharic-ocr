"""Crop line images to their ink, with a small margin.

Fidel's "synthetic" lines put the text in a band ~25% of the image height, so at the
recognizer's 48 px height the text is ~12 px tall and a 100-char line gets fewer CTC
steps (width/8) than characters. A detector would hand us tight boxes, so crop to match.

    # PaddleOCR label files (relpath<TAB>text, paths relative to --root)
    python scripts/crop_lines.py labels --root . --out-dir data/fidel/train_crop \
        data/fidel/paddle/train.txt data/fidel/paddle/val.txt      # writes *_crop.txt
    # every image in a directory (keeps file names), e.g. the Fidel test set
    python scripts/crop_lines.py dir data/fidel/test data/fidel/test_crop
Crops are saved as .jpg, at most MAX_H px tall. Dropped: ink under 12 px tall, blank images,
and images that are one ruled line (see broken()).
    python scripts/crop_lines.py clean --dir data/fidel/test_crop data/fidel/paddle/train_crop.txt
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

MAX_H = 96  # saved crops are at most this tall, as JPEG (full-size PNG crops of Fidel were 18 GB)


def ink_box(gray):
    """(y0, y1, x0, x1) of the ink, or None if it can't be found reliably."""
    h, w = gray.shape
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if bw.mean() > 128:  # mostly "ink": dark background or failed threshold
        return None
    rows = np.where(bw.sum(1) > 255 * max(2, 0.002 * w))[0]
    cols = np.where(bw.sum(0) > 255 * 1)[0]
    if len(rows) < 4 or len(cols) < 4:
        return None
    return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1


def broken(gray):
    """Fidel has line images whose label is a full sentence but whose ink is nothing, or
    one ruled line (the page's header rule). Real text, even faint handwriting, never has
    its ink within 3 px of a straight line (measured: >= 6.5 px); rules sit at ~1 px."""
    if int(gray.max()) - int(gray.min()) < 40:
        return True  # blank: no contrast at all
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.nonzero(bw)
    if len(xs) < 20:
        return True  # blank
    if bw.mean() > 64:
        return False  # threshold caught background shading: can't judge, keep the line
    per_col = np.bincount(xs)
    per_col = per_col[per_col > 0]
    if np.median(per_col) > 4:
        return False  # strokes this thick are text, not a ruled line
    a, b = np.polyfit(xs, ys, 1)
    coverage = len(np.unique(xs)) / gray.shape[1]
    return coverage > 0.5 and float(np.std(ys - (a * xs + b))) < 3.0


def crop(src, dst):
    im = cv2.imread(str(src))
    if im is None:
        return False
    box = ink_box(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    if box is None:  # nothing that looks like text
        return False
    if box is not None:
        y0, y1, x0, x1 = box
        th = y1 - y0
        if th < 12:  # a ruled line or speck, not text (some Fidel images are just a rule)
            return False
        my, mx = max(2, int(0.15 * th)), max(4, int(0.5 * th))
        h, w = im.shape[:2]
        im = im[max(0, y0 - my): min(h, y1 + my), max(0, x0 - mx): min(w, x1 + mx)]
        if broken(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)):
            return False
    h, w = im.shape[:2]
    if h > MAX_H:  # the recognizer trains at 48 and 64 px; keep some headroom, save disk
        im = cv2.resize(im, (max(1, round(w * MAX_H / h)), MAX_H), interpolation=cv2.INTER_AREA)
    dst = dst.with_suffix(".jpg")
    dst.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 92])


def _job(args):
    return crop(*args)


def _ok(path):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return g is not None and not broken(g)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    lb = sub.add_parser("labels")
    lb.add_argument("--root", default=".")
    lb.add_argument("--out-dir", required=True)
    lb.add_argument("files", nargs="+")
    cl = sub.add_parser("clean", help="drop broken lines from existing crops: rewrite label "
                        "files in place (atomically), move broken images of a dir aside")
    cl.add_argument("--root", default=".")
    cl.add_argument("--dir", action="append", default=[], help="crop dir; broken images -> <dir>_broken/")
    cl.add_argument("files", nargs="*")
    dr = sub.add_parser("dir")
    dr.add_argument("src")
    dr.add_argument("dst")
    for p in (lb, dr, cl):
        p.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    if a.mode == "clean":
        root = Path(a.root)
        for f in a.files:
            lines = [l for l in open(f, encoding="utf-8") if l.strip()]
            with Pool(a.workers) as pool:
                ok = pool.map(_ok, [root / l.split("\t", 1)[0] for l in lines], chunksize=200)
            tmp = Path(f + ".tmp")
            tmp.write_text("".join(l for l, k in zip(lines, ok) if k), encoding="utf-8")
            tmp.replace(f)  # readers never see a half-written list
            print(f"{f}: kept {sum(ok)}/{len(lines)}", file=sys.stderr)
        for d in a.dir:
            imgs = sorted(Path(d).glob("*.jpg"))
            with Pool(a.workers) as pool:
                ok = pool.map(_ok, imgs, chunksize=200)
            aside = Path(d + "_broken"); aside.mkdir(exist_ok=True)
            for p, k in zip(imgs, ok):
                if not k:
                    p.replace(aside / p.name)
            print(f"{d}: moved {len(ok) - sum(ok)} broken of {len(ok)} to {aside}", file=sys.stderr)
        return

    if a.mode == "dir":
        srcs = sorted(p for p in Path(a.src).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        with Pool(a.workers) as pool:
            ok = pool.map(_job, [(p, Path(a.dst) / p.name) for p in srcs], chunksize=200)
        print(f"{a.dst}: {sum(ok)}/{len(srcs)} cropped", file=sys.stderr)
        return

    root, out = Path(a.root), Path(a.out_dir)
    for f in a.files:
        rows = [l.rstrip("\n").split("\t", 1) for l in open(f, encoding="utf-8") if l.strip()]
        jobs = [(root / p, out / Path(p).name) for p, _ in rows]
        with Pool(a.workers) as pool:
            ok = pool.map(_job, jobs, chunksize=200)
        dst = Path(f).with_name(Path(f).stem + "_crop.txt")
        rel = out.relative_to(root) if out.is_relative_to(root) else out
        dst.write_text("".join(f"{rel / Path(p).with_suffix('.jpg').name}\t{t}\n" for (p, t), k in zip(rows, ok) if k),
                       encoding="utf-8")
        print(f"{dst}: {sum(ok)}/{len(rows)} lines", file=sys.stderr)


if __name__ == "__main__":
    main()
