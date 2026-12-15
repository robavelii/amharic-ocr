"""Check exported inference models (run from the repo root, with .venv-export).

    rec: python scripts/check_export.py rec --model export/rec_server [--onnx] --labels logs/export_check.txt
    det: python scripts/check_export.py det --model export/det [--onnx] --pages out/pages_v1/val.txt --n 30

rec prints CER/line accuracy over the label list (paths relative to the repo root).
det prints recall/precision of predicted boxes against the page labels (IoU >= 0.5 on
axis-aligned boxes), plus the mean time per page.
"""
import argparse
import json
import os
import sys
import time

W = os.getcwd()
sys.path.insert(0, os.path.join(W, "third_party/PaddleOCR"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402
import tools.infer.utility as utility  # noqa: E402

# tools/infer refuses any exported model whose inference.yml model_name isn't one of
# PaddleOCR's own (a whitelist, not a format check); ours are renamed (amharic_*).
_load_config = utility.load_config


def _load_config_any_name(path):
    c = _load_config(path)
    c.get("Global", {}).pop("model_name", None)
    return c


utility.load_config = _load_config_any_name


PUNCT = set("።፣፤፥፦፧፡.,")


def loose(t):
    """Spaces next to punctuation dropped, ፡፡->።, :- and ፡- -> ፦, ፥->፣, marker dots unified (see constitution_set.py)."""
    t = t.strip().replace("፡፡", "።").replace(":-", "፦").replace("፡-", "፦").replace("፥", "፣").replace("•", ".").replace("·", ".")
    return "".join(c for i, c in enumerate(t)
                   if not (c == " " and ((i and t[i - 1] in PUNCT) or (i + 1 < len(t) and t[i + 1] in PUNCT))))


def make_args(a, **kw):
    args = utility.init_args().parse_args([])
    args.use_gpu = False
    args.use_onnx = a.onnx
    args.cpu_threads = a.threads
    args.enable_mkldnn = False  # oneDNN fails on the det model (ArrayAttribute<DoubleAttribute>)
    for k, v in kw.items():
        setattr(args, k, v)
    return args


def rec(a):
    from tools.infer.predict_rec import TextRecognizer
    path = a.model + ".onnx" if a.onnx else a.model
    r = TextRecognizer(make_args(a, rec_model_dir=path, rec_char_dict_path=os.path.join(W, a.dict),
                                 use_space_char=True, rec_batch_num=8, rec_image_shape="3, 48, 320"))
    items = [l.rstrip("\n").split("\t") for l in open(a.labels, encoding="utf-8") if l.strip()]
    imgs, truths, paths = [], [], []
    for it in items:
        im = cv2.imread(os.path.join(W, it[0]))
        if im is not None:
            imgs.append(im); truths.append(it[1]); paths.append(it[0])
    t0 = time.time()
    res, _ = r(imgs)
    dt = time.time() - t0
    errs = sum(Levenshtein.distance(t, p[0]) for t, p in zip(truths, res))
    lerrs = sum(Levenshtein.distance(loose(t), loose(p[0])) for t, p in zip(truths, res))
    chars = sum(len(t) for t in truths)
    exact = sum(t == p[0] for t, p in zip(truths, res))
    if a.worst:
        rows = sorted(((Levenshtein.distance(loose(t), loose(p[0])) / max(1, len(t)), path_, t, p[0])
                       for path_, t, p in zip(paths, truths, res)), reverse=True)
        with open(a.worst, "w", encoding="utf-8") as f:
            for e, path, t, pr in rows:
                f.write(f"{e:.3f}\t{path}\t{t}\t{pr}\n")
    for t, p in list(zip(truths, res))[: a.show]:
        print(f"  truth: {t[:70]}\n  read:  {p[0][:70]}  ({p[1]:.2f})")
    print(f"{path}: {len(imgs)} lines, CER {errs / max(1, chars):.2%} (loose {lerrs / max(1, chars):.2%}), line acc {exact / max(1, len(imgs)):.1%}, "
          f"{1000 * dt / max(1, len(imgs)):.0f} ms/line on {a.threads} CPU threads")


def box(pts):
    p = np.array(pts, dtype=float).reshape(-1, 2)
    return p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()


def iou(b, c):
    ix = max(0.0, min(b[2], c[2]) - max(b[0], c[0])); iy = max(0.0, min(b[3], c[3]) - max(b[1], c[1]))
    inter = ix * iy
    u = (b[2] - b[0]) * (b[3] - b[1]) + (c[2] - c[0]) * (c[3] - c[1]) - inter
    return inter / u if u > 0 else 0.0


def det(a):
    from tools.infer.predict_det import TextDetector
    path = a.model + ".onnx" if a.onnx else a.model
    d = TextDetector(make_args(a, det_model_dir=path, det_algorithm="DB"))
    root = os.path.dirname(a.pages)
    lines = [l for l in open(a.pages, encoding="utf-8") if l.strip()][: a.n]
    tp = n_gt = n_pred = 0; secs = 0.0
    for l in lines:
        p, js = l.rstrip("\n").split("\t", 1)
        im = cv2.imread(os.path.join(root, p))
        gt = [box(g["points"]) for g in json.loads(js) if g.get("transcription") not in ("###", "*")]
        t0 = time.time(); boxes, _ = d(im); secs += time.time() - t0
        pr = [box(b) for b in boxes]
        used = set()
        for g in gt:
            best = max(((iou(g, q), i) for i, q in enumerate(pr) if i not in used), default=(0, -1))
            if best[0] >= 0.5:
                tp += 1; used.add(best[1])
        n_gt += len(gt); n_pred += len(pr)
    print(f"{path}: {len(lines)} pages, recall {tp / max(1, n_gt):.1%}, precision {tp / max(1, n_pred):.1%}, "
          f"{secs / max(1, len(lines)):.2f} s/page on {a.threads} CPU threads")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["rec", "det"])
    ap.add_argument("--model", required=True, help="export dir (the .onnx file is <dir>.onnx)")
    ap.add_argument("--onnx", action="store_true")
    ap.add_argument("--labels", default="logs/export_check.txt")
    ap.add_argument("--dict", default="dict/amharic_dict_v1.txt")
    ap.add_argument("--pages", default="out/pages_v1/val.txt")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--show", type=int, default=0, help="rec: print this many predictions")
    ap.add_argument("--worst", help="rec: write every line, worst first (cer, image, truth, read)")
    a = ap.parse_args()
    rec(a) if a.kind == "rec" else det(a)


if __name__ == "__main__":
    main()
