"""Recover Unicode text from PDFs whose Amharic fonts lost their Unicode mapping.

Many federal proclamation PDFs embed subsets of Ethiopic fonts (Visual Geez Unicode, VG2000
Main, ...) re-encoded to private codes (U+F001...) in a per-file order, with no ToUnicode map:
text extraction gives control characters. The glyph outlines inside those subsets are the
original font's, though, and other PDFs embed the same fonts *with* a correct ToUnicode map.
So: fingerprint each glyph outline in PDFs that do map to Unicode (reference), then look up
the unmapped glyphs by fingerprint.

    python scripts/glyph_map.py reference --pdfs data/real/proclamations/pdf --out labels/glyph_reference.json
    python scripts/glyph_map.py check FILE.pdf --ref labels/glyph_reference.json   # print recovered text

Library use: FontMapper(ref).pieces(doc, page) -> text pieces with recovered text.
"""
import argparse
import collections
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import pymupdf
from fontTools.ttLib import TTFont

pymupdf.TOOLS.mupdf_display_errors(False)
ETH = re.compile(r"[ሀ-፿]")
SHIFTED = "ሇዯፇ"  # same check as pdf_lines.py
ETHIOPIC_FONT = re.compile(r"ge'?ez|^(?:[A-Z]{6}\+)?VG|ethiop", re.I)  # font names whose codes aren't Unicode text
BOGUS = re.compile(r"[֐-ۿ‌]")  # Hebrew, Arabic, ZWNJ: never in these gazettes


def base(name):
    return re.sub(r"^[A-Z]{6}\+", "", name)


def glyph_key(tt, gname):
    """Outline fingerprint from the glyf table alone (points, contour ends, on-curve flags;
    composites resolved), so fonts with damaged metrics tables still work. None for empty or
    unreadable glyphs (space can't be told apart by shape)."""
    try:
        glyf = tt["glyf"]
        if gname not in glyf.glyphs:
            return None
        coords, ends, flags = glyf[gname].getCoordinates(glyf)
    except Exception:
        return None
    if not len(coords):
        return None
    s = repr(([(round(x), round(y)) for x, y in coords], list(ends), [f & 1 for f in flags]))
    return hashlib.sha1(s.encode()).hexdigest()[:20]


def parse_tounicode(doc, xref):
    """ToUnicode CMap of a font object -> {code (int): text}."""
    t, v = doc.xref_get_key(xref, "ToUnicode")
    if t != "xref":
        return {}
    data = doc.xref_stream(int(v.split()[0])).decode("latin-1")
    out = {}

    def u(h):
        b = bytes.fromhex(h)
        try:
            return b.decode("utf-16-be")
        except UnicodeDecodeError:
            return ""
    for blk in re.findall(r"beginbfchar(.*?)endbfchar", data, re.S):
        for a, b in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]*)>", blk):
            out[int(a, 16)] = u(b)
    for blk in re.findall(r"beginbfrange(.*?)endbfrange", data, re.S):
        for a, b, rest in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*(\[[^\]]*\]|<[0-9A-Fa-f]*>)", blk):
            lo, hi = int(a, 16), int(b, 16)
            if rest.startswith("["):
                for i, h in enumerate(re.findall(r"<([0-9A-Fa-f]*)>", rest)):
                    out[lo + i] = u(h)
            else:
                start = int(rest[1:-1] or "0", 16)
                width = len(rest[1:-1])
                for i in range(hi - lo + 1):
                    out[lo + i] = u(f"{start + i:0{width}X}")
    return out


def font_file(doc, xref):
    """(TTFont, descendant xref) for a font object, or (None, None)."""
    try:
        name, ext, typ, buf = doc.extract_font(xref)
        if not buf or ext not in ("ttf", "otf", "cff"):
            return None, None
        return TTFont(io.BytesIO(buf), lazy=False), xref
    except Exception:
        return None, None


def reference_from_pdf(path, ref):
    """Add (glyph key -> Unicode text) pairs from Type0/Identity fonts that carry ToUnicode."""
    try:
        doc = pymupdf.open(path)
    except Exception:
        return
    seen = set()
    for page in doc:
        for xref, ext, typ, bf, nm, enc in page.get_fonts():
            if xref in seen or typ != "Type0" or "Identity" not in enc:
                continue
            seen.add(xref)
            tu = parse_tounicode(doc, xref)
            if not any(ETH.search(v) for v in tu.values()):
                continue
            if any(c in v for v in tu.values() for c in SHIFTED) or any(BOGUS.search(v) for v in tu.values()):
                continue  # broken maps: whole rows shifted (see pdf_lines.py), or sent to Hebrew/Arabic
            tt, _ = font_file(doc, xref)
            if tt is None:
                continue
            order = tt.getGlyphOrder()
            for cid, text in tu.items():  # Identity CIDToGIDMap: CID == glyph index
                if not text or cid >= len(order):
                    continue
                k = glyph_key(tt, order[cid])
                if k:
                    ref[k][text] += 1


class FontMapper:
    """Glyph-ID based recovery: PyMuPDF's text trace gives each character's glyph index in its
    embedded font, which sidesteps the (re-)encoding entirely."""

    def __init__(self, ref):
        self.ref = ref
        self.cache = {}

    def gid_map(self, doc, xref):
        """glyph index -> Unicode text for a font whose outlines we recognise (at least half of its
        non-empty glyphs are in the reference); None otherwise."""
        key = (doc.name, xref)  # not id(doc): ids are reused once a document is freed
        if key not in self.cache:
            m = None
            tt, _ = font_file(doc, xref)
            if tt is not None and "glyf" in tt:
                order = tt.getGlyphOrder()
                keyed = hits = 0
                m = {}
                for gid, g in enumerate(order):
                    k = glyph_key(tt, g)
                    if not k:
                        continue
                    keyed += 1
                    if k in self.ref:
                        m[gid] = self.ref[k]; hits += 1
                # matches are exact outline matches, so a hit can't be a false positive; glyphs
                # that don't match stay undecodable (their rows are rejected)
                if not hits or hits < 0.5 * keyed:
                    m = None
            self.cache[key] = m
        return self.cache[key]

    def page_fonts(self, doc, page):
        """basefont -> [gid maps] for this page's fonts whose glyphs we recognise (simple and
        Type0/CID: the trace gives glyph indices for both). Meant for PDFs whose text layer is
        unusable; on a page with a correct Unicode map it gives the same text."""
        out = collections.defaultdict(list)
        for xref, ext, typ, bf, nm, enc in page.get_fonts():
            if typ not in ("TrueType", "Type1", "Type1C", "Type0"):
                continue
            m = self.gid_map(doc, xref)
            if m is not None:
                out[base(bf)].append(m)
        return out

    def pieces(self, doc, page):
        """Text pieces [x0, y0, x1, y1, text or None, size] from the page's text trace, with
        recognised fonts decoded by glyph. None text: a glyph we can't decode (the piece is
        unusable). Invisible text (OCR layers of scans) is skipped. Gaps wider than a quarter
        of the font size become spaces; gaps wider than 3x the size start a new piece."""
        fonts = self.page_fonts(doc, page)
        out = []
        placed = collections.defaultdict(list)  # char -> positions already used on this page
        for sp in page.get_texttrace():
            if sp.get("type") == 3 or abs(sp["dir"][1]) > 0.01:
                continue
            maps = fonts.get(base(sp["font"]))
            ethiopic_font = bool(ETHIOPIC_FONT.search(sp["font"]))
            size = sp["size"] or 1.0
            chars = []
            for u, gid, origin, bbox in sp["chars"]:
                if gid < 0:
                    continue  # continuation of the previous glyph's text, no glyph of its own
                if u == 32:
                    ch = " "
                elif maps:
                    cands = {m[gid] for m in maps if gid in m}
                    ch = cands.pop() if len(cands) == 1 else None
                elif ethiopic_font:
                    ch = None  # legacy Ethiopic font we don't recognise (e.g. VG Geez Numbers draws ፩ for "1")
                else:
                    ch = chr(u) if u not in (0xFFFD, 0) and u >= 32 else None
                chars.append((ch, bbox))
            cur, text, last, line_y = None, [], None, None

            def flush():
                if cur is not None and any(c != " " for c in text):
                    out.append(cur + ["".join(text) if None not in text else None, size])

            # one trace span can hold several printed lines (a text object with line moves)
            for ch, bbox in chars:
                x0, y0, x1, y1 = bbox
                if ch is not None and ch != " " and any(
                        abs(x0 - x) < 1.0 and abs(y0 - y) < 1.0 for x, y in placed[ch]):
                    continue  # fake bold: the same character drawn again a fraction of a point away
                if line_y is not None and abs(y0 - line_y) > 0.3 * size:
                    flush(); cur, text, last = None, [], None  # next printed line
                elif last is not None and x0 < last - 1.0:
                    continue  # drawn again further left on the same line: a fake-bold repeat
                elif cur is not None and x0 - last > 3 * size:
                    flush(); cur, text, last = None, [], None  # column jump
                if ch == " " and (not text or text[-1] == " "):
                    continue
                if ch is not None and ch != " ":
                    placed[ch].append((x0, y0))
                if cur is None:
                    cur, line_y = [x0, y0, x1, y1], y0
                elif x0 - last > 0.25 * size and ch != " " and text[-1] != " ":
                    text.append(" ")
                text.append(ch)
                cur = [min(cur[0], x0), min(cur[1], y0), max(cur[2], x1), max(cur[3], y1)]
                last = x1
            flush()
        return out


def load_ref(path):
    raw = json.load(open(path, encoding="utf-8"))
    return {k: v for k, v in raw["map"].items()}


def cmd_reference(a):
    ref = collections.defaultdict(collections.Counter)
    pdfs = sorted(Path(a.pdfs).glob("*.pdf"))
    for i, p in enumerate(pdfs):
        reference_from_pdf(p, ref)
    clean, amb = {}, 0
    for k, c in ref.items():
        (t, n), *rest = c.most_common()
        if rest and rest[0][1] > 0.05 * n:
            amb += 1
            if a.show_ambiguous:
                print("ambiguous:", c.most_common(4), file=sys.stderr)
            continue  # shape shared by different characters: leave unmapped
        clean[k] = t
    eth = sorted({t for t in clean.values() if ETH.search(t)})
    json.dump({"source": str(a.pdfs), "glyphs": len(clean), "map": clean}, open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=0)
    print(f"{len(pdfs)} PDFs -> {len(clean)} glyph shapes ({len(eth)} distinct Ethiopic texts), "
          f"{amb} ambiguous shapes dropped -> {a.out}", file=sys.stderr)


def cmd_check(a):
    fm = FontMapper(load_ref(a.ref))
    doc = pymupdf.open(a.pdf)
    for pno in a.pages:
        page = doc[pno - 1]
        fonts = fm.page_fonts(doc, page)
        print(f"== page {pno}: recognised fonts {sorted(fonts)}")
        for x0, y0, x1, y1, t, size in fm.pieces(doc, page):
            if t is None or ETH.search(t):
                print(f"  {y0:6.1f} {x0:6.1f}  {'[undecodable]' if t is None else t[:90]}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference"); r.add_argument("--pdfs", required=True); r.add_argument("--out", required=True)
    r.add_argument("--show-ambiguous", action="store_true")
    c = sub.add_parser("check"); c.add_argument("pdf"); c.add_argument("--ref", required=True)
    c.add_argument("--pages", type=int, nargs="+", default=[2])
    a = ap.parse_args()
    cmd_reference(a) if a.cmd == "reference" else cmd_check(a)


if __name__ == "__main__":
    main()
