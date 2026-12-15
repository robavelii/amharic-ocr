"""Read line images with an exported ONNX rec model, without PaddleOCR (onnxruntime, OpenCV,
numpy only), and score them against a label file. Same preprocessing as PaddleOCR's
TextRecognizer for these models: height 48, width from the aspect ratio, (x/255 - 0.5)/0.5,
CTC greedy decoding over dict/amharic_dict_v1.txt plus space.

    python scripts/onnx_rec.py --model export/rec_server.onnx --labels LINES.txt [--worst out.tsv]

Label paths are relative to --data-dir (default: the current directory).
"""
import argparse
import math
import os
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
from rapidfuzz.distance import Levenshtein

PUNCT = set("።፣፤፥፦፧፡.,")


def loose(t):
    """As in check_export.py: spaces next to punctuation dropped, ፡፡->።, :- and ፡- -> ፦,
    ፥->፣, marker dots unified."""
    t = t.strip().replace("፡፡", "።").replace(":-", "፦").replace("፡-", "፦").replace("፥", "፣") \
        .replace("•", ".").replace("·", ".")
    return "".join(c for i, c in enumerate(t)
                   if not (c == " " and ((i and t[i - 1] in PUNCT) or (i + 1 < len(t) and t[i + 1] in PUNCT))))


class Recognizer:
    def __init__(self, model, dict_path, threads=8, max_width=3200):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        chars = [l.rstrip("\n") for l in open(dict_path, encoding="utf-8")]
        self.chars = ["<blank>"] + chars + [" "]
        self.max_width = max_width

    def prep(self, img):
        h, w = img.shape[:2]
        W = min(self.max_width, max(16, int(math.ceil(48 * w / h))))
        x = cv2.resize(img, (W, 48)).astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        return x.transpose(2, 0, 1)[None]

    def __call__(self, img):
        out = self.sess.run(None, {self.inp: self.prep(img)})[0][0]  # (T, C)
        idx = out.argmax(1)
        prob = out.max(1)
        text, confs, prev = [], [], -1
        for i, p in zip(idx, prob):
            if i != prev and i != 0 and i < len(self.chars):
                text.append(self.chars[i]); confs.append(p)
            prev = i
        return "".join(text), float(np.mean(confs)) if confs else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="export/rec_server.onnx")
    ap.add_argument("--dict", default="dict/amharic_dict_v1.txt")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--worst", help="write every line, worst first (cer, image, truth, read)")
    a = ap.parse_args()
    rec = Recognizer(a.model, a.dict, a.threads)
    items = [l.rstrip("\n").split("\t") for l in open(a.labels, encoding="utf-8") if l.strip()]
    if a.limit:
        items = items[: a.limit]
    rows, errs, lerrs, chars, exact = [], 0, 0, 0, 0
    t0 = time.time()
    for path, truth in items:
        img = cv2.imread(os.path.join(a.data_dir, path))
        if img is None:
            continue
        pred, _ = rec(img)
        e = Levenshtein.distance(truth, pred)
        le = Levenshtein.distance(loose(truth), loose(pred))
        errs += e; lerrs += le; chars += len(truth); exact += truth == pred
        rows.append((le / max(1, len(truth)), path, truth, pred))
    n = len(rows)
    print(f"{a.labels}: {n} lines, CER {errs / max(1, chars):.2%} (loose {lerrs / max(1, chars):.2%}), "
          f"line acc {exact / max(1, n):.1%}, {1000 * (time.time() - t0) / max(1, n):.0f} ms/line", file=sys.stderr)
    if a.worst:
        with open(a.worst, "w", encoding="utf-8") as f:
            for e, p, t, pr in sorted(rows, reverse=True):
                f.write(f"{e:.3f}\t{p}\t{t}\t{pr}\n")


if __name__ == "__main__":
    main()
