"""Render synthetic Amharic text-line images for recognition training.

Writes PaddleOCR SimpleDataSet format:
    <out>/images/<shard>/<n>.jpg
    <out>/labels.txt         relative/path<TAB>text

Text comes from a corpus (one sentence per line) cut into short segments, mixed
with generated strings: numbers, Ge'ez numerals, dates, phone/TIN/ID formats and
mixed Amharic/English. Every label is filtered against the frozen dictionary and
every (font, text) pair is checked against the font's cmap, so no tofu boxes get
a label they don't show.

Augmentations approximate Ethiopian office paper: photocopy speckle, JPEG,
low-DPI resampling, blur, faded toner, ink bleed, uneven lighting, slight
rotation and perspective, stamp-coloured overlays.

Example:
    python3 synth/render_lines.py --corpus data/text/am.txt --fonts data/fonts \
        --dict dict/amharic_dict_v1.txt --out out/synth_v1 -n 1000000 --workers 64
"""
import argparse
import os
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# --------------------------------------------------------------------------- text

GEEZ_ONES = "፩፪፫፬፭፮፯፰፱"
GEEZ_TENS = "፲፳፴፵፶፷፸፹፺"
ETH_MONTHS = ["መስከረም", "ጥቅምት", "ኅዳር", "ታኅሣሥ", "ጥር", "የካቲት", "መጋቢት",
              "ሚያዝያ", "ግንቦት", "ሰኔ", "ሐምሌ", "ነሐሴ", "ጳጉሜ"]
LATIN_WORDS = ["Addis Ababa", "Bank", "Invoice", "TIN", "VAT", "No.", "Ref", "ID",
               "PLC", "S.C.", "Ltd", "Total", "Birr", "ETB", "Date", "Tel", "P.O.Box",
               "Ethio telecom", "Kebele", "Woreda", "Sub-City", "Fax", "Email"]


def geez_number(n):
    """Integer 1..9999 to Ge'ez numerals."""
    def below_100(k):
        return (GEEZ_TENS[k // 10 - 1] if k >= 10 else "") + (GEEZ_ONES[k % 10 - 1] if k % 10 else "")
    if n < 100:
        return below_100(n)
    hi, lo = divmod(n, 100)
    return ("" if hi == 1 else below_100(hi)) + "፻" + below_100(lo)


def gen_structured(rng, words):
    kind = rng.random()
    if kind < 0.15:
        return f"{rng.randint(1, 30)} {rng.choice(ETH_MONTHS)} {rng.randint(1990, 2020)} ዓ.ም"
    if kind < 0.25:
        return f"{rng.randint(1, 30):02d}/{rng.randint(1, 13):02d}/{rng.randint(1990, 2020)}"
    if kind < 0.35:
        return rng.choice(["09", "07", "+251 9", "011 "]) + "".join(rng.choice("0123456789") for _ in range(8))
    if kind < 0.45:
        return f"{rng.choice(['ብር', 'Birr', 'ETB'])} {rng.randint(1, 9_999_999):,}.{rng.randint(0, 99):02d}"
    if kind < 0.55:
        return geez_number(rng.randint(1, 9999)) + rng.choice(["", " ዓመት", "ኛ", " ቁጥር"])
    if kind < 0.65:
        return rng.choice(["TIN", "ID", "No.", "ቁጥር", "Ref"]) + rng.choice([": ", " ", "/"]) + \
            "".join(rng.choice("0123456789") for _ in range(rng.randint(6, 12)))
    # mixed Amharic + Latin
    parts = [rng.choice(words) for _ in range(rng.randint(1, 3))]
    parts.insert(rng.randint(0, len(parts)), rng.choice(LATIN_WORDS))
    return " ".join(parts)


class TextSource:
    def __init__(self, corpus, charset, max_len, seed, rare_ratio=0.12, min_len=1):
        self.rng = random.Random(seed)
        self.min_len = min_len
        self.rare_ratio = rare_ratio
        self.charset = charset
        self.max_len = max_len
        self.lines = []
        with open(corpus, encoding="utf-8") as f:
            for line in f:
                line = " ".join(line.split())
                if len(line) >= 3 and self._ok(line):
                    self.lines.append(line)
        if not self.lines:
            sys.exit(f"no usable lines in {corpus}")
        self.words = [w for l in self.lines[:20000] for w in l.split() if len(w) > 1][:50000]
        self._build_rare_index()

    def _build_rare_index(self, rare_share=0.002):
        """Index words by the rare Ethiopic letters they contain. A letter is rare when it
        makes up under `rare_share` of the most common letter's count (or never appears)."""
        from collections import Counter
        freq = Counter(c for l in self.lines for c in l if "\u1200" <= c <= "\u135a")
        top = max(freq.values())
        eth = [c for c in self.charset if "\u1200" <= c <= "\u135a"]
        self.rare = sorted(c for c in eth if freq[c] < top * rare_share)
        vocab = {w for l in self.lines for w in l.split() if len(w) > 1}
        self.rare_words = {c: [] for c in self.rare}
        for w in vocab:
            for c in set(w):
                if c in self.rare_words:
                    self.rare_words[c].append(w)
        for v in self.rare_words.values():
            v.sort()

    def sample_rare(self):
        """A short phrase that contains at least one rare letter: real words when the
        corpus has them, otherwise syllable strings mixing rare and common letters."""
        c = self.rng.choice(self.rare)
        ws = self.rare_words[c]
        if ws and self.rng.random() < 0.7:
            out = self.rng.choice(ws)
            while len(out) < self.max_len - 6 and self.rng.random() < 0.6:
                c2 = self.rng.choice(self.rare)
                pool = self.rare_words[c2] or self.words
                out += " " + self.rng.choice(pool)
            return out[: self.max_len].strip()
        common = [ch for w in self.rng.sample(self.words, 3) for ch in w]
        n = self.rng.randint(2, 7)
        syl = "".join(self.rng.choice(self.rare) if self.rng.random() < 0.5 else self.rng.choice(common)
                      for _ in range(n))
        return syl[: self.max_len]

    def _ok(self, s):
        if any(c not in self.charset and c != " " for c in s):
            return False
        eth = sum(1 for c in s if "ሀ" <= c <= "፿")
        letters = sum(1 for c in s if c.isalpha())
        return letters == 0 or eth / letters >= 0.5  # drop mostly-Latin lines

    def sample(self):
        """One label. With min_len > 3, join pieces (corpus spans, structured strings,
        rare-letter phrases) into a long document-style line of min_len..max_len chars."""
        if self.min_len <= 3:
            return self._piece()
        target = self.rng.randint(self.min_len, self.max_len)
        out = self._piece()
        while len(out) < target:
            nxt = self._piece()
            if not nxt:
                continue
            out = f"{out} {nxt}" if out else nxt
        if len(out) > self.max_len:
            cut = out.rfind(" ", 0, self.max_len + 1)
            out = out[: cut if cut >= self.min_len else self.max_len]
        return out.strip()

    def _piece(self):
        r = self.rng.random()
        if r < self.rare_ratio and self.rare:
            return self.sample_rare()
        if r < self.rare_ratio + 0.2:
            s = gen_structured(self.rng, self.words)
            if all(c in self.charset or c == " " for c in s):
                return s[: self.max_len].strip()
        line = self.rng.choice(self.lines)
        words = line.split()
        target = self.rng.randint(3, self.max_len)
        start = self.rng.randrange(len(words))
        out = words[start]
        for w in words[start + 1:]:
            if len(out) + 1 + len(w) > target:
                break
            out += " " + w
        return out[: self.max_len].strip()

# --------------------------------------------------------------------------- fonts


def load_fonts(font_dir):
    fonts = []
    for p in sorted(Path(font_dir).rglob("*")):
        if p.suffix.lower() not in (".ttf", ".otf"):
            continue
        try:
            cmap = set(TTFont(str(p), fontNumber=0, lazy=True).getBestCmap().keys())
        except Exception as e:  # noqa: BLE001
            print(f"skip font {p}: {e}", file=sys.stderr)
            continue
        if 0x1200 not in cmap:
            continue
        fonts.append((str(p), cmap))
    if not fonts:
        sys.exit(f"no Ethiopic fonts in {font_dir}")
    return fonts

# --------------------------------------------------------------------------- render


def paper_color(rng):
    base = rng.randint(200, 255)
    tint = [rng.randint(-12, 6) for _ in range(3)]
    return tuple(max(0, min(255, base + t)) for t in tint)


def ink_color(rng):
    if rng.random() < 0.85:
        v = rng.randint(0, 70)
        return (v, v, v)
    return rng.choice([(20, 30, 120), (30, 40, 90), (110, 20, 20)])  # blue / dark blue / red pen


def render_one(text, font_path, rng, height=48):
    size = rng.randint(28, 64)
    font = ImageFont.truetype(font_path, size)
    l, t, r, b = font.getbbox(text)
    pad_x = rng.randint(2, 16)
    pad_y = rng.randint(2, 12)
    w, h = r - l + 2 * pad_x, b - t + 2 * pad_y
    img = Image.new("RGB", (w, h), paper_color(rng))
    draw = ImageDraw.Draw(img)
    stroke = 1 if rng.random() < 0.08 else 0
    draw.text((pad_x - l, pad_y - t), text, font=font, fill=ink_color(rng),
              stroke_width=stroke, stroke_fill=ink_color(rng))
    return augment(img, rng)


def augment(img, rng):
    arr_ops = []
    # geometry
    if rng.random() < 0.5:
        img = img.rotate(rng.uniform(-2.5, 2.5), resample=Image.Resampling.BICUBIC, expand=True,
                         fillcolor=img.getpixel((0, 0)))
    if rng.random() < 0.3:
        w, h = img.size
        d = 0.04
        quad = [rng.uniform(0, d) * w, rng.uniform(0, d) * h,
                rng.uniform(0, d) * w, h - rng.uniform(0, d) * h,
                w - rng.uniform(0, d) * w, h - rng.uniform(0, d) * h,
                w - rng.uniform(0, d) * w, rng.uniform(0, d) * h]
        img = img.transform((w, h), Image.Transform.QUAD, quad, resample=Image.Resampling.BICUBIC,
                            fillcolor=img.getpixel((0, 0)))
    # ink thickness
    r = rng.random()
    if r < 0.12:
        img = img.filter(ImageFilter.MinFilter(3))  # bleed / bold toner
    elif r < 0.22:
        img = img.filter(ImageFilter.MaxFilter(3))  # thin / faded strokes
    # low DPI / fax
    if rng.random() < 0.35:
        w, h = img.size
        f = rng.uniform(0.35, 0.7)
        img = img.resize((max(8, int(w * f)), max(8, int(h * f))), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.3)))

    a = np.asarray(img).astype(np.float32)
    # uneven light / phone shadow
    if rng.random() < 0.3:
        h, w = a.shape[:2]
        g = np.linspace(rng.uniform(0.6, 1.0), rng.uniform(0.9, 1.1), w)[None, :, None]
        a = a * g
    # faded toner: compress contrast
    if rng.random() < 0.25:
        lo = rng.uniform(40, 120)
        a = lo + a * (255 - lo) / 255
    # stamp-coloured overlay blob
    if rng.random() < 0.06:
        h, w = a.shape[:2]
        cx, cy, rad = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(h * 0.6, h * 2)
        yy, xx = np.mgrid[0:h, 0:w]
        ring = np.abs(np.hypot(xx - cx, yy - cy) - rad) < rng.uniform(1.5, 4)
        col = np.array(rng.choice([(60, 60, 200), (200, 60, 60), (120, 60, 160)]), np.float32)
        a[ring] = a[ring] * 0.4 + col * 0.6
    # gaussian noise + photocopy speckle
    if rng.random() < 0.5:
        a += np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 12), a.shape)
    if rng.random() < 0.2:
        h, w = a.shape[:2]
        n = int(h * w * rng.uniform(0.001, 0.01))
        nr = np.random.default_rng(rng.randrange(1 << 30))
        ys, xs = nr.integers(0, h, n), nr.integers(0, w, n)
        a[ys, xs] = nr.choice([0, 255], n)[:, None]
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if rng.random() < 0.2:
        img = img.convert("L").convert("RGB")
    return img


# --------------------------------------------------------------------------- workers

G = {}


def init_worker(args, charset, fonts):
    G["args"] = args
    G["fonts"] = fonts
    G["charset"] = charset


def work(job):
    worker_id, start, count = job
    args = G["args"]
    rng = random.Random(args.seed * 1_000_003 + worker_id)
    if "src" not in G:  # load the corpus once per process, not per job
        G["src"] = TextSource(args.corpus, G["charset"], args.max_len, 0, args.rare_ratio, args.min_len)
    src = G["src"]
    src.rng = random.Random(rng.randrange(1 << 30))
    out = Path(args.out)
    rows = []
    for i in range(start, start + count):
        for _ in range(20):
            text = src.sample()
            if not text:
                continue
            cps = {ord(c) for c in text if c != " "}
            fonts = [f for f in G["fonts"] if cps <= f[1]]
            if fonts:
                break
        else:
            continue
        font_path = rng.choice(fonts)[0]
        img = None
        for _ in range(4):  # stacked augmentations can wash a line out; re-roll those
            try:
                cand = render_one(text, font_path, rng)
            except Exception as e:  # noqa: BLE001
                print(f"render failed ({font_path}): {e}", file=sys.stderr)
                break
            g = np.asarray(cand.convert("L"), dtype=np.float32)
            if np.percentile(g, 95) - np.percentile(g, 3) >= args.min_contrast:
                img = cand
                break
        if img is None:
            continue
        h = 48
        w = max(16, round(img.width * h / img.height))
        img = img.resize((w, h), Image.Resampling.BICUBIC)
        rel = f"images/{i // 10000:04d}/{i:08d}.jpg"
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        img.save(out / rel, quality=rng.randint(55, 95))
        rows.append(f"{rel}\t{text}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--fonts", required=True)
    ap.add_argument("--dict", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("-n", type=int, default=1000)
    ap.add_argument("--max-len", type=int, default=25,
                    help="max characters per line; keep <= CTC time steps / 1.6 for the input width")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--min-len", type=int, default=1,
                    help="join pieces into lines of at least this many chars (long-line stage)")
    ap.add_argument("--rare-ratio", type=float, default=0.12,
                    help="share of lines built around rare Ethiopic letters")
    ap.add_argument("--min-contrast", type=float, default=70,
                    help="min gray-level spread (p95-p3) between paper and ink")
    args = ap.parse_args()

    charset = set(Path(args.dict).read_text(encoding="utf-8").split("\n")) - {""}
    fonts = load_fonts(args.fonts)
    print(f"{len(fonts)} Ethiopic fonts: {[Path(f).name for f, _ in fonts]}")
    Path(args.out).mkdir(parents=True, exist_ok=True)

    chunk = 2000
    jobs, i, wid = [], 0, 0
    while i < args.n:
        c = min(chunk, args.n - i)
        jobs.append((wid, i, c))
        i += c
        wid += 1
    done = 0
    with Pool(args.workers, initializer=init_worker, initargs=(args, charset, fonts)) as pool, \
            open(Path(args.out) / "labels.txt", "w", encoding="utf-8") as lf:
        for rows in pool.imap_unordered(work, jobs):
            lf.write("\n".join(rows) + ("\n" if rows else ""))
            done += len(rows)
            print(f"\r{done}/{args.n}", end="", flush=True)
    print(f"\nwrote {done} lines to {args.out}/labels.txt")


if __name__ == "__main__":
    main()
