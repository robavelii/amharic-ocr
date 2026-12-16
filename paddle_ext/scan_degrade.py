"""ScanDegrade: make clean rendered line images look like scanned print, on the fly.

Copied into PaddleOCR's ppocr/data/imaug by scripts/patch_paddleocr.sh. Only images whose
path contains one of `match` are touched (the proclamation lines rendered from PDFs), so
Fidel and synthetic lines keep their own look. Each step is random; with probability
1 - prob the image is left clean.

Real scans in our tests (the constitution) are 20-35 px high, with thick or broken strokes,
grey or binarised backgrounds, slight skew and JPEG noise; the steps aim at that.
"""
import cv2
import numpy as np


class ScanDegrade(object):
    def __init__(self, prob=0.8, match=("proclamations",), **kwargs):
        self.prob = prob
        self.match = tuple(match)

    def __call__(self, data):
        path = data.get("img_path", "")
        if not any(m in path for m in self.match) or np.random.rand() > self.prob:
            return data
        img = data["image"]
        if not isinstance(img, np.ndarray) or img.ndim < 2 or min(img.shape[:2]) < 8:
            return data
        data["image"] = degrade(img)
        return data


def degrade(img, rng=np.random):
    color = img.ndim == 3
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if color else img.copy()
    h, w = g.shape

    if rng.rand() < 0.3:  # skew
        ang = rng.uniform(-1.5, 1.5)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        g = cv2.warpAffine(g, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    r = rng.rand()  # stroke weight: ink spread (erode grows dark text) or thin/broken strokes
    if r < 0.35:
        g = cv2.erode(g, np.ones((2, 2), np.uint8))
    elif r < 0.5:
        g = cv2.dilate(g, np.ones((2, 2), np.uint8))

    if rng.rand() < 0.8:  # low resolution: scanned lines are often 18-36 px high
        nh = int(rng.uniform(16, 36))
        if nh < h:
            nw = max(8, int(round(w * nh / h)))
            g = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA)
            if rng.rand() < 0.4:  # some pipelines upscale again
                g = cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)
            h, w = g.shape

    if rng.rand() < 0.5:
        s = rng.uniform(0.3, 1.0)
        g = cv2.GaussianBlur(g, (0, 0), s)

    if rng.rand() < 0.25:  # binarised scan
        _, g = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif rng.rand() < 0.6:  # grey paper, faded ink
        paper = rng.uniform(175, 250)
        ink = rng.uniform(0, 90)
        g = (ink + g.astype(np.float32) / 255.0 * (paper - ink))
        g = np.clip(g, 0, 255).astype(np.uint8)

    if rng.rand() < 0.4:
        n = rng.normal(0, rng.uniform(3, 14), g.shape)
        g = np.clip(g.astype(np.float32) + n, 0, 255).astype(np.uint8)

    if rng.rand() < 0.5:
        q = int(rng.uniform(25, 75))
        ok, enc = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            g = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)

    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) if color else g


if __name__ == "__main__":  # write before/after samples: python scan_degrade.py out_dir img...
    import sys
    from pathlib import Path
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    np.random.seed(0)
    for p in sys.argv[2:]:
        im = cv2.imread(p)
        rows = [im] + [degrade(im) for _ in range(5)]
        W = max(x.shape[1] for x in rows)
        rows = [cv2.copyMakeBorder(cv2.resize(x, (int(x.shape[1] * 48 / x.shape[0]), 48)), 2, 2, 0,
                                   max(0, W * 2 - int(x.shape[1] * 48 / x.shape[0])), cv2.BORDER_CONSTANT,
                                   value=(255, 128, 128)) for x in rows]
        W = max(x.shape[1] for x in rows)
        rows = [cv2.copyMakeBorder(x, 0, 0, 0, W - x.shape[1], cv2.BORDER_CONSTANT, value=(255, 128, 128)) for x in rows]
        cv2.imwrite(str(out / Path(p).name.replace(".jpg", "_deg.png")), np.vstack(rows))
