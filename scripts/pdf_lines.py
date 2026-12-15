"""Labelled Amharic lines from born-digital PDFs (the federal proclamations): the text comes
from the PDF itself, so labels are exact wherever the PDF's text layer is real Unicode.

    python scripts/pdf_lines.py --root data/real/proclamations [--dpi 200] [--test-every 10]

Per page: text spans with positions (PyMuPDF) -> lines that are clean Unicode Amharic (any
Latin letter or legacy-font junk drops the line: English column, mastheads in VG2000,
numbers in legacy Ge'ez number fonts) -> pieces on one visual line merged (e.g. a "ሀ)"
marker and its text) -> page rendered at --dpi, boxes in pixels.

--mode legacy (with --ref from scripts/glyph_map.py): the PDFs whose Amharic fonts lost their
Unicode mapping, decoded by glyph shape, into a separate --root; laws the unicode pass already
covers are left out, so the two sets never share a law.

Split by proclamation number (every --test-every'th number among the PDFs that give lines
is test), so a law is never in both. PDFs whose text layer has a shifted Unicode map are
skipped (see SHIFTED). Identical files (the site lists most laws twice) are
skipped. Output under --root:
  test/pages/*.jpg, test/pages.txt (page<TAB>[{"transcription","points"}] - only the
      Amharic lines are labelled; English/masthead text on the page is not),
  {test,train}/lines/*.jpg and lines.txt (crop<TAB>text), stats.tsv per PDF.
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pymupdf

ETH = re.compile(r"[ሀ-፿]")
OK_CHARS = re.compile(r"^[ሀ-፿0-9 ()/.,:;!?%\-–—\"'“”‘’«»\[\]]+$")


def clean(t):
    return re.sub(r"\s+", " ", t.replace(" ", " ")).strip()


def amharic_line(t):
    """Clean Unicode Amharic: only Ethiopic, digits, spaces and common punctuation, and
    mostly Ethiopic letters."""
    if not t or not OK_CHARS.match(t):
        return False
    eth = len(ETH.findall(t))
    return eth >= 3 and eth >= 0.6 * len(t.replace(" ", ""))


FM = None  # glyph_map.FontMapper in --mode legacy (set per worker)


def legacy_pieces(page):
    """Text pieces decoded by glyph shape (scripts/glyph_map.py); undecodable pieces get U+FFFD,
    so the rows they end up in are rejected (and crops overlapping them dropped)."""
    return [[x0, y0, x1, y1, "\ufffd" if t is None else t, size]
            for x0, y0, x1, y1, t, size in FM.pieces(page.parent, page)]


def page_lines(page, legacy=False):
    """-> [(x0, y0, x1, y1, text)] in PDF points, visual lines of clean Amharic."""
    if legacy:
        return merge_rows(legacy_pieces(page), tight=True)
    pieces = []
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if not spans or abs(ln["dir"][1]) > 0.01:  # skip rotated text
                continue
            t = clean(" ".join(s["text"] for s in sorted(spans, key=lambda s: s["bbox"][0])))
            x0 = min(s["bbox"][0] for s in spans); x1 = max(s["bbox"][2] for s in spans)
            y0 = min(s["bbox"][1] for s in spans); y1 = max(s["bbox"][3] for s in spans)
            size = max(s["size"] for s in spans)
            pieces.append([x0, y0, x1, y1, t, size])
    return merge_rows(pieces)


def merge_rows(pieces, tight=False):
    """Pieces on the same visual line merged when the horizontal gap is small. tight: pieces
    are fragments (glyph-decoded text-trace spans, which split words at font changes), so a
    gap under a quarter of the font size joins without a space."""
    if tight:
        return select(merge_fragments(pieces))
    pieces.sort(key=lambda p: (round((p[1] + p[3]) / 2), p[0]))
    rows = []
    for p in pieces:
        for r in rows:
            ov = min(p[3], r[3]) - max(p[1], r[1])
            if ov > 0.5 * min(p[3] - p[1], r[3] - r[1]) and 0 <= p[0] - r[2] < 3.0 * max(p[5], r[5]):
                r[2] = max(r[2], p[2]); r[1] = min(r[1], p[1]); r[3] = max(r[3], p[3])
                r[4] = r[4] + " " + p[4]; r[5] = max(r[5], p[5])
                break
        else:
            rows.append(list(p))
    return select(rows)


def select(rows):
    """Rows of clean Amharic, minus those whose box overlaps a rejected row."""
    keep = [r for r in rows if amharic_line(clean(r[4]))]
    other = [r for r in rows if not amharic_line(clean(r[4]))]

    def hits(a, b):  # boxes overlap (with a little slack)
        return a[0] < b[2] - 1 and b[0] < a[2] - 1 and a[1] < b[3] - 1 and b[1] < a[3] - 1
    # a crop that also shows rejected text (legacy-font masthead numbers, English) would not
    # match its label
    return [(r[0], r[1], r[2], r[3], clean(r[4])) for r in keep if not any(hits(r, o) for o in other)]


def merge_fragments(pieces):
    """merge_rows for text-trace fragments: group into printed lines by vertical overlap first,
    then read each line left to right (fragments of one line have slightly different vertical
    centres, so sorting by centre would visit them out of order), splitting at gaps over 3x the
    font size and joining with a space only where the gap is over a quarter of it."""
    lines = []  # [y0, y1, [pieces]]
    for p in sorted(pieces, key=lambda p: (p[1] + p[3]) / 2):
        for ln in lines:
            ov = min(p[3], ln[1]) - max(p[1], ln[0])
            if ov > 0.5 * min(p[3] - p[1], ln[1] - ln[0]):
                ln[0] = min(ln[0], p[1]); ln[1] = max(ln[1], p[3]); ln[2].append(p)
                break
        else:
            lines.append([p[1], p[3], [p]])
    rows = []
    for _, _, ps in lines:
        ps.sort(key=lambda p: p[0])
        r = None
        for p in ps:
            size = max(p[5], r[5]) if r else p[5]
            if r is not None and -1.0 <= p[0] - r[2] < 3.0 * size:
                sep = "" if p[0] - r[2] < 0.25 * size else " "
                r[2] = max(r[2], p[2]); r[1] = min(r[1], p[1]); r[3] = max(r[3], p[3])
                r[4] = r[4] + sep + p[4]; r[5] = size
            else:
                if r is not None:
                    rows.append(r)
                r = list(p)
        if r is not None:
            rows.append(r)
    return rows


# Some PDFs carry a broken ToUnicode map that shifts whole consonant rows down one code point
# (ለ->ሇ, ድ->ዴ, ል->ሌ, ፈ->ፇ): the page shows correct text but the text layer is wrong. These
# code points are all but unused in real Amharic, so a PDF that has them is skipped whole.
SHIFTED = "\u1207\u12ef\u1347"


def shifted_map(texts):
    eth = sum(len(ETH.findall(t)) for t in texts)
    return sum(t.count(c) for t in texts for c in SHIFTED) > 0.002 * max(1, eth)


def count_lines(pdf, legacy=False):
    try:
        lines = [ln[4] for pg in pymupdf.open(pdf) for ln in page_lines(pg, legacy)]
    except Exception:
        return 0
    return 0 if shifted_map(lines) else len(lines)


def count_legacy(pdf):
    return count_lines(pdf, legacy=True)


def init_worker(ref):
    global FM
    if ref:
        sys.path.insert(0, str(Path(__file__).parent))
        import glyph_map
        FM = glyph_map.FontMapper(glyph_map.load_ref(ref))


def job(args):
    pdf, root, split, dpi, keep_pages, legacy = args
    out = []
    try:
        doc = pymupdf.open(pdf)
    except Exception as e:
        return pdf.name, 0, 0, f"open failed: {e}", out
    z = dpi / 72.0
    npages = 0
    per_page = [page_lines(pg, legacy) for pg in doc]
    if shifted_map([ln[4] for pl in per_page for ln in pl]):
        return pdf.name, len(doc), 0, "skipped: shifted Unicode map", out
    for pno, page in enumerate(doc):
        lines = per_page[pno]
        if len(lines) < 3:
            continue
        npages += 1
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        stem = f"{pdf.stem}_p{pno + 1:03d}"
        boxes = []
        for k, (x0, y0, x1, y1, t) in enumerate(lines):
            X0, Y0, X1, Y1 = int(x0 * z), int(y0 * z), int(np.ceil(x1 * z)), int(np.ceil(y1 * z))
            pad = int(0.15 * (Y1 - Y0)) + 1
            # little sideways padding: justified lines run up to the column rule
            crop = img[max(0, Y0 - pad): Y1 + pad, max(0, X0 - 3): X1 + 3]
            if crop.size == 0 or crop.min() > 200:  # nothing drawn there: text layer without ink
                continue
            f = root / split / "lines" / f"{stem}_{k:03d}.jpg"
            cv2.imwrite(str(f), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            out.append(("line", split, f"{f}\t{t}\n"))
            boxes.append({"transcription": t, "points": [[X0, Y0], [X1, Y0], [X1, Y1], [X0, Y1]]})
        if keep_pages and boxes:
            pf = root / split / "pages" / f"{stem}.jpg"
            cv2.imwrite(str(pf), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            out.append(("page", split, f"{pf}\t{json.dumps(boxes, ensure_ascii=False)}\n"))
    n_lines = sum(1 for o in out if o[0] == "line")
    return pdf.name, len(doc), npages, f"{n_lines} lines", out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/real/proclamations")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--test-every", type=int, default=10)
    ap.add_argument("--test-offset", type=int, default=0,
                    help="start of the every-Nth test pick (law sizes vary a lot; the legacy set uses 2)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mode", choices=["unicode", "legacy"], default="unicode",
                    help="legacy: only the PDFs the unicode pass can't use, decoded by glyph shape "
                         "(needs --ref); laws the unicode pass covers are left out entirely")
    ap.add_argument("--pdf-dir", help="default: <root>/pdf")
    ap.add_argument("--ref", help="glyph reference (scripts/glyph_map.py reference)")
    a = ap.parse_args()
    root = Path(a.root)
    legacy = a.mode == "legacy"
    if legacy and not a.ref:
        ap.error("--mode legacy needs --ref")
    pdf_dir = Path(a.pdf_dir) if a.pdf_dir else root / "pdf"
    pdfs, seen, dups = [], set(), 0
    for p in sorted(pdf_dir.glob("*.pdf"))[: a.limit or None]:
        h = hashlib.sha1(p.read_bytes()).hexdigest()
        if h in seen:  # the site lists most proclamations twice, as identical files
            dups += 1; continue
        seen.add(h); pdfs.append(p)
    print(f"{len(pdfs)} distinct PDFs ({dups} duplicates skipped)", file=sys.stderr)
    # Most of the site's PDFs are in legacy fonts and give no lines, so pick test laws among
    # the ones that do (a text-only pass, no rendering).
    with Pool(a.workers) as pool:
        counts = pool.map(count_lines, pdfs)
    nums = sorted({p.stem.split("_", 1)[1] for p, c in zip(pdfs, counts) if c})
    if legacy:
        covered = set(nums)
        pdfs = [p for p, c in zip(pdfs, counts) if not c and p.stem.split("_", 1)[1] not in covered]
        with Pool(a.workers, initializer=init_worker, initargs=(a.ref,)) as pool:
            counts = pool.map(count_legacy, pdfs)
        nums = sorted({p.stem.split("_", 1)[1] for p, c in zip(pdfs, counts) if c})
        pdfs = [p for p, c in zip(pdfs, counts) if c]
    test_nums = set(nums[a.test_offset:: a.test_every])
    print(f"{len(nums)} proclamations with {'glyph-decoded' if legacy else 'Unicode'} Amharic lines, "
          f"{len(test_nums)} for test", file=sys.stderr)
    for s in ("test", "train"):
        shutil.rmtree(root / s, ignore_errors=True)  # no stale crops from an earlier split
    for s in ("test", "train"):
        (root / s / "lines").mkdir(parents=True, exist_ok=True)
    (root / "test" / "pages").mkdir(parents=True, exist_ok=True)
    jobs = []
    for p in pdfs:
        split = "test" if p.stem.split("_", 1)[1] in test_nums else "train"
        jobs.append((p, root, split, a.dpi, split == "test", legacy))
    files = {(k, s): open(root / s / ("lines.txt" if k == "line" else "pages.txt"), "w", encoding="utf-8")
             for k in ("line", "page") for s in ("test", "train") if not (k == "page" and s == "train")}
    stats = open(root / "stats.tsv", "w", encoding="utf-8")
    stats.write("pdf\tpages\tpages_with_amharic\tresult\n")
    with Pool(a.workers, initializer=init_worker, initargs=(a.ref if legacy else None,)) as pool:
        for name, n, npg, msg, out in pool.imap_unordered(job, jobs):
            for kind, split, line in out:
                files[(kind, split)].write(line)
            stats.write(f"{name}\t{n}\t{npg}\t{msg}\n")
    for f in files.values():
        f.close()
    for s in ("test", "train"):
        n = sum(1 for _ in open(root / s / "lines.txt", encoding="utf-8"))
        print(f"{s}: {n} lines", file=sys.stderr)
    print(f"test pages: {sum(1 for _ in open(root / 'test' / 'pages.txt', encoding='utf-8'))}; "
          f"test proclamations: {len(test_nums)} of {len(nums)}", file=sys.stderr)


if __name__ == "__main__":
    main()
