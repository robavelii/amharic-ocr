"""Render synthetic document pages with a box around every text line, for fine-tuning
PaddleOCR text detection (DB) on Amharic office documents.

Page types: letters (letterhead, ref/date, subject, paragraphs, signature), forms
(label: value fields, boxes, checkboxes), tables/invoices (ruled grid, header row,
totals) and ID cards. Signatures, stamp rings, rules and logos are drawn WITHOUT labels
so the detector learns they aren't text. Pages then get scan/photo damage: small
rotation, perspective, blur, noise, shadows, JPEG; the boxes are warped with them.

Output (PaddleOCR det format, paths relative to --out):
    <out>/images/<n>.jpg
    <out>/labels.txt     images/<n>.jpg<TAB>[{"transcription": "...", "points": [[x,y]x4]}, ...]

    python synth/render_pages.py --corpus data/text/am_train.txt --fonts data/fonts \
        --dict dict/amharic_dict_v1.txt --out out/pages_v1 -n 4000 --workers 8
"""
import argparse
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_lines import ETH_MONTHS, TextSource, gen_structured, geez_number, load_fonts  # noqa: E402

FORM_LABELS = ["ስም", "የአባት ስም", "የአያት ስም", "ጾታ", "ዕድሜ", "የትውልድ ቀን", "ዜግነት", "ክልል",
               "ዞን", "ወረዳ", "ቀበሌ", "የቤት ቁጥር", "ስልክ ቁጥር", "ኢሜይል", "ሥራ", "የትምህርት ደረጃ",
               "የጋብቻ ሁኔታ", "የመታወቂያ ቁጥር", "ፊርማ", "ቀን", "አድራሻ", "የሂሳብ ቁጥር", "የግብር ከፋይ መለያ ቁጥር"]
TABLE_HEADS = ["ተ.ቁ", "የዕቃው ዓይነት", "መለኪያ", "ብዛት", "የአንዱ ዋጋ", "ጠቅላላ ዋጋ", "ምርመራ",
               "No.", "Description", "Qty", "Unit Price", "Amount", "ዝርዝር", "ቀን"]
ORGS = ["የኢትዮጵያ ፌዴራላዊ ዴሞክራሲያዊ ሪፐብሊክ", "የኢትዮጵያ ንግድ ባንክ", "የአዲስ አበባ ከተማ አስተዳደር",
        "የገቢዎች ሚኒስቴር", "ኢትዮ ቴሌኮም", "የትምህርት ሚኒስቴር", "አዋሽ ባንክ አ.ማ", "የጤና ሚኒስቴር",
        "የፍትህ ሚኒስቴር", "ዳሸን ባንክ አ.ማ", "የኢትዮጵያ ኤሌክትሪክ አገልግሎት"]

G = {}


class Page:
    def __init__(self, w, h, rng):
        self.rng = rng
        base = rng.randint(225, 255)
        self.img = Image.new("RGB", (w, h), tuple(min(255, base + rng.randint(-8, 4)) for _ in range(3)))
        self.draw = ImageDraw.Draw(self.img)
        self.boxes = []
        self.w, self.h = w, h
        self.ink = (rng.randint(0, 50),) * 3
        paths = [f for f, _ in G["fonts"]]
        family = rng.choice(["NotoSans", "NotoSerif", "Abyssinica"])
        fam = [p for p in paths if family in p] or paths
        reg = [p for p in fam if "w700" not in p and "w900" not in p] or fam
        bold = [p for p in fam if "w700" in p or "w900" in p] or fam
        self.reg_path, self.bold_path = rng.choice(reg), rng.choice(bold)
        self._cache = {}

    def font(self, size, cps=None, bold=False):
        """Same face for measuring and drawing: one regular and one bold face per page,
        and a fixed fallback for characters they don't cover (usually Latin)."""
        path = self.bold_path if bold else self.reg_path
        if cps and not cps <= G["cmaps"][path]:
            cover = [f for f, cm in G["fonts"] if cps <= cm]
            path = sorted(cover)[0] if cover else path
        key = (path, size)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(path, size)
        return self._cache[key]

    def text(self, x, y, s, size, bold=False, ink=None, label=True, font=None):
        """Draw one line; returns (right, bottom) or None if it doesn't fit."""
        s = s.strip()
        if not s:
            return None
        f = font or self.font(size, {ord(c) for c in s if c != " "}, bold)
        l, t, r, b = self.draw.textbbox((x, y), s, font=f)
        if r > self.w - 5 or b > self.h - 5 or l < 0:
            return None
        self.draw.text((x, y), s, font=f, fill=ink or self.ink)
        if label:
            p = 2
            self.boxes.append({"transcription": s,
                               "points": [[l - p, t - p], [r + p, t - p], [r + p, b + p], [l - p, b + p]]})
        return r, b

    def width_of(self, s, size, bold=False):
        f = self.font(size, {ord(c) for c in s if c != " "}, bold)
        l, _, r, _ = self.draw.textbbox((0, 0), s, font=f)
        return r - l, f

    # unlabelled marks -------------------------------------------------------
    def signature(self, x, y, w, h):
        pts = []
        for i in range(self.rng.randint(8, 18)):
            pts.append((x + w * i / 17 + self.rng.uniform(-10, 10), y + self.rng.uniform(0, h)))
        self.draw.line(pts, fill=self.rng.choice([(20, 30, 120), (20, 20, 20)]), width=self.rng.randint(2, 4),
                       joint="curve")

    def stamp(self, cx, cy, r):
        col = self.rng.choice([(40, 60, 180), (170, 40, 50), (110, 50, 150)])
        overlay = Image.new("RGBA", self.img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        a = self.rng.randint(110, 190)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=col + (a,), width=self.rng.randint(3, 6))
        d.ellipse((cx - r * 0.72, cy - r * 0.72, cx + r * 0.72, cy + r * 0.72), outline=col + (a,), width=2)
        self.img = Image.alpha_composite(self.img.convert("RGBA"), overlay).convert("RGB")
        self.draw = ImageDraw.Draw(self.img)

    def logo(self, x, y, s):
        col = tuple(self.rng.randint(0, 150) for _ in range(3))
        if self.rng.random() < 0.5:
            self.draw.ellipse((x, y, x + s, y + s), outline=col, width=4)
            self.draw.polygon([(x + s / 2, y + 8), (x + s - 10, y + s - 10), (x + 10, y + s - 10)], outline=col, width=3)
        else:
            self.draw.rectangle((x, y, x + s, y + s), outline=col, width=4)
            self.draw.line((x, y, x + s, y + s), fill=col, width=3)


def words(src, n):
    out = []
    while len(out) < n:
        out += src.rng.choice(src.lines).split()
    return out[:n]


def paragraph(pg, src, x0, y, width, size, lines, indent=True):
    lh = int(size * src.rng.uniform(1.45, 1.9))
    ws = words(src, 400)
    i = 0
    for li in range(lines):
        x = x0 + (int(size * 2) if (li == 0 and indent) else 0)
        cur = ""
        while i < len(ws):
            cand = (cur + " " + ws[i]).strip()
            w, _ = pg.width_of(cand, size)
            if x + w > x0 + width:
                break
            cur = cand
            i += 1
        if not cur:
            break
        if src.rng.random() < 0.08 and li == lines - 1:
            cur = " ".join(cur.split()[: max(1, len(cur.split()) // 2)])  # short last line
        if pg.text(x, y, cur, size) is None:
            return y
        y += lh
    return y


def letter(pg, src):
    rng = pg.rng
    m = int(pg.w * rng.uniform(0.07, 0.12))
    y = m // 2
    if rng.random() < 0.7:
        pg.logo(m, y, int(pg.w * 0.08))
    org = rng.choice(ORGS)
    size = int(pg.w * rng.uniform(0.022, 0.032))
    w, _ = pg.width_of(org, size, bold=True)
    r = pg.text(max(m, (pg.w - w) // 2), y + 10, org, size, bold=True)
    y = (r[1] if r else y + size) + int(size * 0.5)
    if rng.random() < 0.6:
        en = rng.choice(["Federal Democratic Republic of Ethiopia", "Commercial Bank of Ethiopia",
                         "Addis Ababa City Administration", "Ministry of Revenues", "Ethio telecom"])
        w, _ = pg.width_of(en, int(size * 0.8))
        r = pg.text(max(m, (pg.w - w) // 2), y, en, int(size * 0.8))
        y = (r[1] if r else y) + 10
    pg.draw.line((m, y + 8, pg.w - m, y + 8), fill=pg.ink, width=rng.randint(1, 4))
    y += 30
    body = int(pg.w * rng.uniform(0.014, 0.02))
    ref = f"ቁጥር {rng.choice(['ሀ', 'ለ', 'መ', 'ገ'])}/{rng.randint(1, 999)}/{rng.randint(2010, 2018)}"
    date = f"ቀን {rng.randint(1, 30)} {rng.choice(ETH_MONTHS)} {rng.randint(2010, 2018)} ዓ.ም"
    for s in (ref, date):
        w, _ = pg.width_of(s, body)
        r = pg.text(pg.w - m - w, y, s, body)
        y = (r[1] if r else y) + int(body * 0.8)
    y += body
    for s in (f"ለ{rng.choice(src.words)}", rng.choice(["አዲስ አበባ", "ባሕር ዳር", "ሐዋሳ", "መቀሌ", "አዳማ"])):
        r = pg.text(m, y, s, body)
        y = (r[1] if r else y) + int(body * 0.7)
    y += body
    subj = "ጉዳዩ፡- " + " ".join(words(src, rng.randint(3, 7)))
    r = pg.text(m + int(pg.w * 0.15), y, subj, body, bold=True)
    y = (r[1] if r else y) + body * 2
    for _ in range(rng.randint(3, 8)):
        y = paragraph(pg, src, m, y, pg.w - 2 * m, body, rng.randint(2, 7)) + int(body * 0.8)
        if y > pg.h * 0.8:
            break
    r = pg.text(pg.w - m - int(pg.w * 0.3), y + body, rng.choice(["ከሰላምታ ጋር", "ከሠላምታ ጋር", "With regards"]), body)
    if r:
        pg.signature(pg.w - m - int(pg.w * 0.3), r[1] + 10, int(pg.w * 0.2), 50)
        if rng.random() < 0.7:
            pg.stamp(pg.w - m - int(pg.w * 0.22), r[1] + 60, int(pg.w * rng.uniform(0.06, 0.09)))


def form(pg, src):
    rng = pg.rng
    m = int(pg.w * rng.uniform(0.06, 0.1))
    size = int(pg.w * rng.uniform(0.022, 0.03))
    title = rng.choice(["የማመልከቻ ቅጽ", "የደንበኛ መረጃ ቅጽ", "የሂሳብ መክፈቻ ቅጽ", "የምዝገባ ቅጽ", "የፈቃድ ማመልከቻ"])
    w, _ = pg.width_of(title, size, bold=True)
    r = pg.text((pg.w - w) // 2, m // 2, title, size, bold=True)
    y = (r[1] if r else m) + size
    body = int(pg.w * rng.uniform(0.014, 0.019))
    two_col = rng.random() < 0.5
    colw = (pg.w - 2 * m) // (2 if two_col else 1)
    labels = rng.sample(FORM_LABELS, k=min(len(FORM_LABELS), rng.randint(8, 18)))
    col = 0
    for lab in labels:
        x = m + col * colw
        r = pg.text(x, y, lab + rng.choice(["፡", ":", "፡-", ""]), body)
        if not r:
            break
        vx = r[0] + rng.randint(10, 30)
        style = rng.random()
        if style < 0.35:  # underline to fill
            pg.draw.line((vx, r[1] + 2, x + colw - 20, r[1] + 2), fill=pg.ink, width=1)
        elif style < 0.6:  # boxed field
            pg.draw.rectangle((vx - 4, y - 6, x + colw - 20, r[1] + 6), outline=pg.ink, width=1)
        if rng.random() < 0.75:  # filled-in value, often in blue
            val = gen_structured(rng, src.words) if rng.random() < 0.4 else " ".join(words(src, rng.randint(1, 3)))
            ink = rng.choice([(25, 35, 130), (20, 20, 20)])
            vsize = int(body * rng.uniform(0.95, 1.15))
            val = val[:40]
            while val and vx + pg.width_of(val, vsize)[0] > x + colw - 25:  # stay inside the column
                val = val[:-1]
            pg.text(vx, y - rng.randint(0, 4), val, vsize, ink=ink)
        if rng.random() < 0.15:  # checkboxes
            cx = vx
            for opt in rng.sample(["ወንድ", "ሴት", "አዎ", "አይደለም", "ያገባ", "ያላገባ"], 2):
                pg.draw.rectangle((cx, y, cx + body, y + body), outline=pg.ink, width=2)
                rr = pg.text(cx + body + 8, y, opt, body)
                cx = (rr[0] if rr else cx) + 30
        if two_col:
            col ^= 1
            if col == 0:
                y = r[1] + int(body * rng.uniform(1.3, 2.2))
        else:
            y = r[1] + int(body * rng.uniform(1.3, 2.2))
        if y > pg.h * 0.85:
            break
    pg.signature(pg.w - m - 250, min(pg.h - 120, y + 40), 200, 50)


def table(pg, src):
    rng = pg.rng
    m = int(pg.w * rng.uniform(0.05, 0.09))
    body = int(pg.w * rng.uniform(0.013, 0.018))
    head = rng.choice(["የክፍያ መጠየቂያ", "ደረሰኝ", "Invoice / የክፍያ ደረሰኝ", "የዕቃ ዝርዝር", "Proforma Invoice"])
    r = pg.text(m, m // 2, head, int(body * 1.6), bold=True)
    y = (r[1] if r else m) + body
    for _ in range(rng.randint(1, 4)):
        r = pg.text(m, y, gen_structured(rng, src.words), body)
        y = (r[1] if r else y) + int(body * 0.8)
    y += body
    ncol = rng.randint(3, 6)
    heads = rng.sample(TABLE_HEADS, ncol)
    weights = [rng.uniform(0.6, 2.5) for _ in range(ncol)]
    xs = [m]
    for wgt in weights:
        xs.append(xs[-1] + int((pg.w - 2 * m) * wgt / sum(weights)))
    rh = int(body * rng.uniform(1.8, 2.4))
    rows = rng.randint(4, 18)
    grid = rng.random() < 0.8
    top = y
    for ri in range(rows + 1):
        if y + rh > pg.h - m:
            break
        for ci in range(ncol):
            cw = xs[ci + 1] - xs[ci]
            if ri == 0:
                s = heads[ci]
            elif ci == 0:
                s = str(ri) if rng.random() < 0.7 else geez_number(ri)
            elif rng.random() < 0.5:
                s = f"{rng.randint(1, 99999):,}.{rng.randint(0, 99):02d}"
            else:
                s = " ".join(words(src, rng.randint(1, 3)))
            while s and pg.width_of(s, body)[0] > cw - 12:
                s = s[:-1]
            if s.strip() and rng.random() > 0.05:
                pg.text(xs[ci] + 6, y + (rh - body) // 3, s, body, bold=(ri == 0))
        y += rh
        if grid or ri == 0:
            pg.draw.line((xs[0], y, xs[-1], y), fill=pg.ink, width=1)
    if grid:
        pg.draw.line((xs[0], top, xs[-1], top), fill=pg.ink, width=1)
        for x in xs:
            pg.draw.line((x, top, x, y), fill=pg.ink, width=1)
    y += body
    tot = f"{rng.choice(['ጠቅላላ ድምር', 'Total', 'ድምር', 'ተ.እ.ታ 15%'])}: {rng.randint(100, 9999999):,}.00"
    w, _ = pg.width_of(tot, body)
    pg.text(xs[-1] - w, y, tot, body, bold=True)
    if rng.random() < 0.6:
        pg.stamp(int(pg.w * rng.uniform(0.25, 0.75)), min(pg.h - 100, y + 80), int(pg.w * 0.07))


def idcard(pg, src):
    rng = pg.rng
    m = int(pg.w * 0.05)
    pg.draw.rectangle((5, 5, pg.w - 5, pg.h - 5), outline=pg.ink, width=3)
    body = int(pg.h * rng.uniform(0.045, 0.06))
    r = pg.text(m, m // 2, rng.choice(["የነዋሪነት መታወቂያ", "የሠራተኛ መታወቂያ", "የተማሪ መታወቂያ", "ብሔራዊ መታወቂያ"]),
                int(body * 1.3), bold=True)
    y = (r[1] if r else m) + body // 2
    px = int(pg.w * 0.05)
    pg.draw.rectangle((px, y, px + int(pg.w * 0.25), y + int(pg.h * 0.5)), fill=(200, 200, 200), outline=pg.ink)
    x = px + int(pg.w * 0.3)
    for lab in rng.sample(FORM_LABELS[:12], rng.randint(4, 7)):
        val = gen_structured(rng, src.words) if rng.random() < 0.4 else " ".join(words(src, rng.randint(1, 2)))
        r = pg.text(x, y, f"{lab}: {val}"[:45], body)
        if not r:
            break
        y = r[1] + body // 2
    pg.signature(x, pg.h - int(pg.h * 0.18), int(pg.w * 0.25), 30)


def damage(pg, rng):
    img = np.asarray(pg.img).astype(np.float32)
    h, w = img.shape[:2]
    pts = [np.array(b["points"], np.float32) for b in pg.boxes]
    # geometry: perspective (phone photo) or small rotation (scanner skew)
    if rng.random() < 0.35:
        d = rng.uniform(0.01, 0.06)
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[rng.uniform(0, d) * w, rng.uniform(0, d) * h], [w - rng.uniform(0, d) * w, rng.uniform(0, d) * h],
                          [w - rng.uniform(0, d) * w, h - rng.uniform(0, d) * h], [rng.uniform(0, d) * w, h - rng.uniform(0, d) * h]])
        M = cv2.getPerspectiveTransform(src, dst)
    else:
        a = rng.uniform(-3, 3) if rng.random() < 0.6 else 0
        M = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0), [0, 0, 1]])
    border = tuple(int(v) for v in rng.choice([(60, 60, 60), (230, 230, 230), (120, 100, 80)]))
    img = cv2.warpPerspective(img, M, (w, h), borderValue=border)
    pts = [cv2.perspectiveTransform(p[None], M)[0] for p in pts]
    if rng.random() < 0.3:  # uneven light
        g = np.linspace(rng.uniform(0.55, 1.0), rng.uniform(0.9, 1.1), w)[None, :, None]
        img *= g
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.5))
    if rng.random() < 0.5:
        img += np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 10), img.shape)
    if rng.random() < 0.2:  # photocopy: grayscale + contrast
        gray = img.mean(axis=2, keepdims=True)
        img = np.repeat(np.clip((gray - 128) * rng.uniform(1.2, 1.8) + 128, 0, 255), 3, axis=2)
    if rng.random() < 0.25:  # low resolution
        f = rng.uniform(0.45, 0.75)
        img = cv2.resize(cv2.resize(img, (int(w * f), int(h * f))), (w, h))
    img = np.clip(img, 0, 255).astype(np.uint8)
    boxes = []
    for b, p in zip(pg.boxes, pts):
        p[:, 0] = p[:, 0].clip(0, w - 1)
        p[:, 1] = p[:, 1].clip(0, h - 1)
        boxes.append({"transcription": b["transcription"], "points": [[round(float(x), 1), round(float(y), 1)] for x, y in p]})
    return img, boxes


def work(job):
    wid, start, count = job
    args = G["args"]
    rng = random.Random(args.seed * 7919 + wid)
    if "src" not in G:
        G["src"] = TextSource(args.corpus, G["charset"], 60, 0, 0.08)
    src = G["src"]
    src.rng = random.Random(rng.randrange(1 << 30))
    out = Path(args.out)
    rows = []
    for i in range(start, start + count):
        kind = rng.choices(["letter", "form", "table", "id"], [0.45, 0.25, 0.22, 0.08])[0]
        if kind == "id":
            w = rng.randint(900, 1300)
            h = int(w / 1.586)
        else:
            w = rng.randint(1000, 1500)
            h = int(w * rng.choice([1.414, 1.414, 1.3, 1.6]))
        pg = Page(w, h, rng)
        try:
            {"letter": letter, "form": form, "table": table, "id": idcard}[kind](pg, src)
            img, boxes = damage(pg, rng)
        except Exception as e:  # noqa: BLE001
            print(f"page {i} ({kind}) failed: {e}", file=sys.stderr)
            continue
        if len(boxes) < 3:
            continue
        rel = f"images/{i // 1000:03d}/{i:06d}.jpg"
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / rel), img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, rng.randint(60, 95)])
        rows.append(f"{rel}\t{json.dumps(boxes, ensure_ascii=False)}")
    return rows


def init_worker(args, charset, fonts):
    G.update(args=args, charset=charset, fonts=fonts, cmaps={f: c for f, c in fonts})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--fonts", required=True)
    ap.add_argument("--dict", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("-n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    charset = set(Path(args.dict).read_text(encoding="utf-8").split("\n")) - {""}
    fonts = load_fonts(args.fonts)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    jobs, i, wid = [], 0, 0
    while i < args.n:
        c = min(50, args.n - i)
        jobs.append((wid, i, c))
        i += c
        wid += 1
    done = 0
    with Pool(args.workers, initializer=init_worker, initargs=(args, charset, fonts)) as pool, \
            open(Path(args.out) / "labels.txt", "w", encoding="utf-8") as lf:
        for rows in pool.imap_unordered(work, jobs):
            if rows:
                lf.write("\n".join(rows) + "\n")
            done += len(rows)
            print(f"\r{done}/{args.n}", end="", flush=True)
    print(f"\nwrote {done} pages to {args.out}/labels.txt")


if __name__ == "__main__":
    main()
