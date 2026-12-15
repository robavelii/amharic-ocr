"""Read whole pages with the exported models: detect text lines, merge boxes that sit on
the same row, read each row. Run from the repo root with .venv-export (CPU).

    python scripts/page_ocr.py --pages data/real/constitution/pages --out data/real/constitution/ocr.jsonl

One JSON object per page: {"image": path, "lines": [{"box": [x0,y0,x1,y1], "text", "conf"}]},
lines top to bottom. Rows: boxes whose vertical overlap is over half the shorter box are one
line (a list marker such as "፩·" is often detected apart from its text).
--script ethiopic first reads every detected box and keeps only those that are mostly Ethiopic
(bilingual pages: the English column is dropped without having to cut the page).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_export import W, make_args  # noqa: E402  (sets up PaddleOCR imports + model_name patch)

import cv2  # noqa: E402
import numpy as np  # noqa: E402


def rows(boxes):
    """Axis-aligned boxes -> row boxes, top to bottom."""
    bs = sorted(([float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]
                 for p in (np.array(b).reshape(-1, 2) for b in boxes)), key=lambda b: (b[1] + b[3]) / 2)
    out = []
    for b in bs:
        for r in out:
            ov = min(b[3], r[3]) - max(b[1], r[1])
            if ov > 0.5 * min(b[3] - b[1], r[3] - r[1]):
                r[:] = [min(r[0], b[0]), min(r[1], b[1]), max(r[2], b[2]), max(r[3], b[3])]
                break
        else:
            out.append(list(b))
    return sorted(out, key=lambda r: r[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True, help="dir of page images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--det", default="export/det")
    ap.add_argument("--rec", default="export/rec_server", help="export dir; <dir>.onnx is used if present")
    ap.add_argument("--pad", type=float, default=0.15, help="vertical padding of each row crop, x row height")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--script", choices=["any", "ethiopic"], default="any")
    a = ap.parse_args()
    a.onnx = False
    from tools.infer.predict_det import TextDetector
    from tools.infer.predict_rec import TextRecognizer
    det = TextDetector(make_args(a, det_model_dir=a.det, det_algorithm="DB",
                                 det_limit_type="min", det_limit_side_len=736))
    a.onnx = os.path.exists(a.rec + ".onnx")
    rec = TextRecognizer(make_args(a, rec_model_dir=a.rec + ".onnx" if a.onnx else a.rec,
                                   rec_char_dict_path=os.path.join(W, "dict/amharic_dict_v1.txt"),
                                   use_space_char=True, rec_batch_num=8, rec_image_shape="3, 48, 320"))
    names = sorted(f for f in os.listdir(a.pages) if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif")))
    with open(a.out, "w", encoding="utf-8") as f:
        for n in names:
            p = os.path.join(a.pages, n)
            im = cv2.imread(p)
            boxes, _ = det(im)
            if a.script == "ethiopic" and len(boxes):
                ims = [im[max(0, int(b[:, 1].min())): int(b[:, 1].max()) + 1, max(0, int(b[:, 0].min())): int(b[:, 0].max()) + 1]
                       for b in (np.array(x).reshape(-1, 2) for x in boxes)]
                reads, _ = rec(ims)
                keep = []
                for b, (t, _c) in zip(boxes, reads):
                    eth = sum(1 for c in t if "\u1200" <= c <= "\u137f" and c not in "።፣፤፥፦፧፡")  # incl. Ge'ez numerals
                    lat = sum(1 for c in t if c.isascii() and c.isalnum())
                    if eth and eth >= lat:
                        keep.append(b)
                boxes = keep
            rs = rows(boxes)
            crops = []
            for x0, y0, x1, y1 in rs:
                pad = a.pad * (y1 - y0)
                crops.append(im[max(0, int(y0 - pad)): int(y1 + pad) + 1, max(0, int(x0 - pad)): int(x1 + pad) + 1])
            res, _ = rec(crops) if crops else ([], 0)
            lines = [{"box": [round(v) for v in r], "text": t, "conf": round(float(c), 3)} for r, (t, c) in zip(rs, res)]
            f.write(json.dumps({"image": p, "lines": lines}, ensure_ascii=False) + "\n")
            print(f"{n}: {len(lines)} lines", file=sys.stderr)


if __name__ == "__main__":
    main()
