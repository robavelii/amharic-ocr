"""Real-page test set from the 1995 FDRE Constitution (Negarit Gazeta scan, WIPO Lex 7438,
144 dpi, Amharic left column / English right) with Wikisource's typed text as a label guide.
Official legislative text: not protected (Proclamation 410/2004 Art. 5(b)); see
docs/real_data_sources.md.

    python scripts/constitution_set.py prep    # raw/p-*.png -> pages/page_NN.png (deskewed)
    (python scripts/page_ocr.py --pages data/real/constitution/pages --script ethiopic \
         --out data/real/constitution/ocr.jsonl)    # Amharic lines only; English column dropped
    python scripts/constitution_set.py align   # ocr.jsonl + Wikisource -> align.jsonl (per line: read, reference)
    python scripts/constitution_set.py labels  # align.jsonl (+ labels/constitution_overrides.tsv) -> labels.jsonl, review.tsv
    python scripts/constitution_set.py sheet --start 0 --n 25   # review images, read vs label
    python scripts/constitution_set.py build   # labels -> test/ (line crops + lines.txt, pages.txt, page text)
    python scripts/constitution_set.py score   # the page reader's own lines vs labels + missed text

Label rule: the scan is the truth; Wikisource only guides. Per line, the model's reading and
the matched Wikisource span are merged chunk by chunk: punctuation, quotes and spacing come
from the reading (what is printed, e.g. no hyphen in "ኢሰብዓዊ", quotes Wikisource dropped);
letters come from Wikisource, except letters that sound alike (ሰ/ሠ, ጸ/ፀ ...): Wikisource
modernises those spellings (መሠረት) while the print has መሰረት, so they follow the reading.
Unmatched lines and poor matches go to review.tsv and are fixed by eye in
labels/constitution_overrides.tsv (page<TAB>line<TAB>label, or "-" to drop the line).
Lines with no letters are dropped.
Page 1 (the gazette cover, laid out across both columns) is left out."""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

D = Path("data/real/constitution")
OVERRIDES = Path("labels/constitution_overrides.tsv")  # hand-checked labels, kept in git


def deskew(gray):
    """Rotate so text rows are horizontal: the angle (-2..2 deg, 0.1 steps) whose row-ink
    profile is sharpest. Some pages are scanned visibly rotated, which leaves no straight
    gap between the columns."""
    small = cv2.resize(gray, None, fx=0.5, fy=0.5)
    inv = (small < 128).astype(np.float32)
    h, w = inv.shape
    best = (0.0, -1.0)
    for ang in np.arange(-2.0, 2.01, 0.1):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        r = cv2.warpAffine(inv, m, (w, h), flags=cv2.INTER_NEAREST)
        sc = float(np.var(r.sum(1)))
        if sc > best[1]:
            best = (float(ang), sc)
    ang = best[0]
    if abs(ang) < 0.05:
        return gray, 0.0
    H, W = gray.shape
    m = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
    return cv2.warpAffine(gray, m, (W, H), flags=cv2.INTER_LINEAR, borderValue=255), ang


def prep(a):
    out = D / "pages"
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted((D / "raw").glob("p-*.png")):
        g, ang = deskew(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))
        n = int(p.stem.split("-")[1]) + 1  # PDF page number
        cv2.imwrite(str(out / f"page_{n:02d}.png"), g)
        print(f"page {n}: rotated {ang:+.1f} deg", file=sys.stderr)


ONES = "፩፪፫፬፭፮፯፰፱"
TENS = "፲፳፴፵፶፷፸፹፺"


def geez(n):
    """Integer -> Ge'ez numeral as this gazette prints it (1..9999 is all it needs)."""
    if n <= 0:
        return str(n)
    if n >= 10000:
        return geez(n // 10000) + "፼" + (geez(n % 10000) if n % 10000 else "")
    hi, lo = divmod(n, 100)
    def two(v):
        return (TENS[v // 10 - 1] if v >= 10 else "") + (ONES[v % 10 - 1] if v % 10 else "")
    if hi == 0:
        return two(lo)
    return two(hi) + "፻" + two(lo)  # this print writes 101 as ፩፻፩, not ፻፩


def norm(t):
    """Spelling-neutral form used only for matching: punctuation variants unified, spaces squeezed."""
    t = t.replace("፡፡", "።").replace("::", "።").replace("፡", " ").replace("·", ".")
    t = re.sub(r"[“”\"«»'`’‘]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def reference():
    """Wikisource wikitext -> one string in the scan's conventions (Ge'ez numerals, ።)."""
    paras = []
    for line in open(D / "raw/wikisource_constitution.wikitext", encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith(("{{", "}}", "|", "[[")):
            continue
        line = re.sub(r"^=+|=+$", "", line).strip()
        line = re.sub(r"^(አንቀጽ \d+) - ", r"\1 ", line)  # "አንቀጽ 18 - title": two lines in the scan
        line = re.sub(r"\d+", lambda m: geez(int(m.group())), line)
        paras.append(line.replace("፡፡", "።"))
    return " ".join(paras)


def semiglobal(q, t):
    """Best match of q anywhere in t (free start and end in t): (cost, start, end)."""
    n = len(t)
    prev = np.zeros(n + 1, dtype=np.int32)  # row 0: empty q matches anywhere for free
    start = np.arange(n + 1, dtype=np.int32)
    tv = np.frombuffer(t.encode("utf-32-le"), dtype=np.uint32)
    for ch in q:
        c = ord(ch)
        cur = np.empty_like(prev); cst = np.empty_like(start)
        cur[0] = prev[0] + 1; cst[0] = start[0]
        sub = prev[:-1] + (tv != c)
        dele = prev[1:] + 1
        best = np.minimum(sub, dele)
        bst = np.where(sub <= dele, start[:-1], start[1:])
        # insertions (left neighbour) need a running scan
        for j in range(1, n + 1):
            v, s0 = best[j - 1], bst[j - 1]
            if cur[j - 1] + 1 < v:
                v, s0 = cur[j - 1] + 1, cst[j - 1]
            cur[j] = v; cst[j] = s0
        prev, start = cur, cst
    e = int(np.argmin(prev))
    return int(prev[e]), int(start[e]), e


def header(image):
    """Running head of the Amharic column, e.g. "ገጽ ፮ ፌዴራል ነጋሪት ጋዜጣ ቁጥር ፩ ነሐሴ ፲፭ ቀን ፲፱፻፹፯ ዓ.ም."."""
    n = int(Path(image).stem.split("_")[1])
    return f"ገጽ {geez(n)} ፌዴራል ነጋሪት ጋዜጣ ቁጥር ፩ ነሐሴ ፲፭ ቀን ፲፱፻፹፯ ዓ.ም."


def align(a):
    ref = reference()
    rn = norm(ref)
    pages = [json.loads(l) for l in open(D / "ocr.jsonl", encoding="utf-8")]
    pos = misses = 0
    out = open(D / "align.jsonl", "w", encoding="utf-8")
    for pg in pages:
        if Path(pg["image"]).stem == "page_01":  # cover page: both columns interleaved
            out.write(json.dumps(pg, ensure_ascii=False) + "\n"); continue
        for ln in pg["lines"]:
            q = norm(ln["text"])
            if ln is pg["lines"][0] and Levenshtein.normalized_distance(q, header(pg["image"])) < 0.4:
                ln.update(ref=None, cost=None, header=header(pg["image"])); continue
            if len(q) < 2:
                ln.update(ref=None, cost=None); continue
            if misses >= 2 and len(letters(q)) >= 12:
                # lost: find this line anywhere ahead (fast fuzzy search), then resume there
                al = fuzz.partial_ratio_alignment(q, rn[pos:], score_cutoff=80)
                if al is not None:
                    pos = pos + al.dest_start
            lo = max(0, pos - 40); hi = min(len(rn), pos + 3 * len(q) + 200)
            cost, s0, e = semiglobal(q, rn[lo:hi])
            s0 += lo; e += lo
            # refine both ends by edit distance with spaces ignored (the model often drops
            # or adds a space; words also break across lines with no hyphen). Ties go to
            # spans that start and end on a word boundary.
            qs = q.replace(" ", "")
            def score(s1, e1):
                bound = (s1 == 0 or rn[s1 - 1] == " ") + (e1 == len(rn) or rn[e1] == " ")
                return (Levenshtein.distance(qs, rn[s1:e1].replace(" ", "")), -bound)
            best = (*score(s0, e), s0, e)
            for ds in range(-3, 4):
                for de in range(-3, 4):
                    s1, e1 = s0 + ds, e + de
                    if 0 <= s1 < e1 <= len(rn) and (sc := score(s1, e1)) < best[:2]:
                        best = (*sc, s1, e1)
            cost, _, s0, e = best
            ok = cost <= max(3, 0.25 * len(qs))
            ln.update(ref=rn[s0:e].strip() if ok else None, cost=cost, span=[s0, e] if ok else None)
            if ok:
                pos = e; misses = 0
            else:
                misses += 1
        out.write(json.dumps(pg, ensure_ascii=False) + "\n")
        n = len(pg["lines"]); m = sum(1 for l in pg["lines"] if l.get("ref") is not None)
        same = sum(1 for l in pg["lines"] if l.get("ref") is not None and norm(l["text"]) == l["ref"])
        print(f"{Path(pg['image']).name}: {n} lines, {m} matched, {same} identical", file=sys.stderr)


ETH_PUNCT = set("።፣፤፥፦፧፡")
SOUNDALIKE = [set("ሀሐኀኸ"), set("ሰሠ"), set("ጸፀ"), set("አዐ")]


def is_letter(c):
    return c.isalpha() or "\u1369" <= c <= "\u137c"  # Ge'ez numerals count as letters


def base(c):
    """Same consonant family (e.g. ሰ ሱ ሲ ሳ ...) -> one key, for the sound-alike check."""
    o = ord(c)
    return chr(o - (o - 0x1200) % 8) if 0x1200 <= o < 0x1380 else c


def soundalike(a, b):
    ka, kb = base(a), base(b)
    return ka != kb and any(ka in g and kb in g for g in SOUNDALIKE)


def letters(t):
    return "".join(c for c in t if is_letter(c))


def merge(read, ref):
    """-> (label, needs_review)."""
    out, review = [], False
    for op, i1, i2, j1, j2 in Levenshtein.opcodes(read, ref):
        r, w = read[i1:i2], ref[j1:j2]
        if op == "equal":
            out.append(r); continue
        if not any(is_letter(c) for c in r + w):
            # ፥/፣ unreadable at 144 dpi: trust the text; "_" and "~" are the model reading
            # underlines and specks, not printed characters
            out.append(w if ("፣" in w and "፥" in r) else r.replace("_", " ").replace("~", ""))
            continue
        if len(r) == len(w) and all(x == y or soundalike(x, y) for x, y in zip(r, w)):
            # the print spells these as read (checked by eye: መሰረት, ጽኑ ...);
            # Wikisource is a modernised re-typing (መሠረት, ፅኑ)
            out.append(r); continue
        out.append(w)
    label = re.sub(r"\s+", " ", "".join(out)).strip()
    label = re.sub(r"^([\u1369-\u137c]+)\s*[•·.\-]?\s+", r"\1. ", label)  # list marker "፩·" -> "፩."
    return label, review


def labels(a):
    over = {}
    if OVERRIDES.exists():
        for l in open(OVERRIDES, encoding="utf-8"):
            if l.strip() and not l.startswith("#"):
                pg, i, t = l.rstrip("\n").split("\t", 2)
                over[(pg, int(i))] = t
    out = open(D / "labels.jsonl", "w", encoding="utf-8")
    rev = open(D / "review.tsv", "w", encoding="utf-8")
    counts = {"lines": 0, "review": 0, "overridden": 0, "dropped": 0}
    for l in open(D / "align.jsonl", encoding="utf-8"):
        pg = json.loads(l)
        name = Path(pg["image"]).stem
        if name == "page_01":
            continue
        lines = []
        for i, ln in enumerate(pg["lines"]):
            why = ""
            if ln.get("header"):
                label = ln["header"]
            elif not letters(ln["text"]):
                counts["dropped"] += 1; continue  # specks and stray marks
            elif ln.get("ref") is None:
                label, why = ln["text"], "no match"
            else:
                label, sa = merge(ln["text"], ln["ref"])
                if sa:
                    why = "sound-alike letters"
                else:
                    lr, ll = letters(ln["text"]), letters(label)
                    d = Levenshtein.distance(lr, ll)
                    if d > max(1, 0.15 * len(ll)):
                        why = f"poor match ({d})"
            if (name, i) in over:
                label, why = over[(name, i)], ""
                counts["overridden"] += 1
            if label == "-":
                counts["dropped"] += 1; continue
            counts["lines"] += 1
            if why:
                counts["review"] += 1
                rev.write(f"{name}\t{i}\t{why}\t{ln['text']}\t{label}\n")
            lines.append({"i": i, "box": ln["box"], "read": ln["text"], "label": label, "review": bool(why)})
        out.write(json.dumps({"image": pg["image"], "lines": lines}, ensure_ascii=False) + "\n")
    print(counts, file=sys.stderr)


def sheet(a):
    """Review image: each line crop with the model's reading and the label under it."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(a.font, 26)
    rows = [l.rstrip("\n").split("\t") for l in open(D / "review.tsv", encoding="utf-8")][a.start: a.start + a.n]
    tiles = []
    for name, i, why, read, label in rows:
        pg = json.loads([l for l in open(D / "align.jsonl", encoding="utf-8") if f"{name}.png" in l][0])
        x0, y0, x1, y1 = pg["lines"][int(i)]["box"]
        im = Image.open(pg["image"]).convert("RGB").crop((max(0, x0 - 6), max(0, y0 - 5), x1 + 6, y1 + 5))
        im = im.resize((im.width * 2, im.height * 2))
        t = Image.new("RGB", (1300, im.height + 80), "white")
        t.paste(im, (0, 0))
        d = ImageDraw.Draw(t)
        d.text((0, im.height + 4), f"{name}/{i} {why} R: {read}", font=font, fill=(160, 0, 0))
        d.text((0, im.height + 40), f"L: {label}", font=font, fill=(0, 90, 0))
        tiles.append(t)
    H = sum(t.height for t in tiles)
    sh = Image.new("RGB", (1300, H), "white"); y = 0
    for t in tiles:
        sh.paste(t, (0, y)); y += t.height
    sh.save(a.out)
    print(f"{len(tiles)} lines -> {a.out}", file=sys.stderr)


def loose(t):
    """Scoring form: spaces next to Ethiopic punctuation dropped, ፥->፣, marker dots unified
    (at 144 dpi these can't be told apart by eye either)."""
    t = t.replace("፥", "፣").replace("•", ".").replace("·", ".")
    out = []
    for i, c in enumerate(t):
        if c == " " and ((i and t[i - 1] in ETH_PUNCT | set(".,")) or (i + 1 < len(t) and t[i + 1] in ETH_PUNCT | set(".,"))):
            continue
        out.append(c)
    return "".join(out)


def build(a):
    T = D / "test"
    (T / "lines").mkdir(parents=True, exist_ok=True)
    lines_out, pages_out = [], []
    (T / "text").mkdir(exist_ok=True)
    for l in open(D / "labels.jsonl", encoding="utf-8"):
        pg = json.loads(l)
        name = Path(pg["image"]).stem
        im = cv2.imread(pg["image"])
        boxes = []
        for ln in pg["lines"]:
            x0, y0, x1, y1 = ln["box"]
            pad = 0.15 * (y1 - y0)
            crop = im[max(0, int(y0 - pad)): int(y1 + pad) + 1, max(0, int(x0 - pad)): int(x1 + pad) + 1]
            f = T / "lines" / f"{name}_{ln['i']:03d}.jpg"
            cv2.imwrite(str(f), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lines_out.append(f"{f}\t{ln['label']}\n")
            boxes.append({"transcription": ln["label"], "points": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]})
        pages_out.append(f"{pg['image']}\t{json.dumps(boxes, ensure_ascii=False)}\n")
        (T / "text" / f"{name}.txt").write_text("".join(ln["label"] + "\n" for ln in pg["lines"]), encoding="utf-8")
    (T / "lines.txt").write_text("".join(lines_out), encoding="utf-8")
    (T / "pages.txt").write_text("".join(pages_out), encoding="utf-8")
    print(f"{len(lines_out)} lines, {len(pages_out)} pages -> {T}", file=sys.stderr)


def score(a):
    """The page reader's output (align.jsonl 'text') against the labels, plus an estimate of
    text the detector missed entirely: Wikisource characters skipped between consecutive
    matched lines (a whole skipped line shows up as a gap; normal gaps are ~0)."""
    ed = eds = n = exact = 0
    for l in open(D / "labels.jsonl", encoding="utf-8"):
        for ln in json.loads(l)["lines"]:
            ed += Levenshtein.distance(ln["read"].strip(), ln["label"])
            eds += Levenshtein.distance(loose(ln["read"].strip()), loose(ln["label"]))
            n += len(ln["label"]); exact += loose(ln["read"].strip()) == loose(ln["label"])
    nl = sum(len(json.loads(l)["lines"]) for l in open(D / "labels.jsonl", encoding="utf-8"))
    print(f"lines {nl}, chars {n}: CER {ed / n:.2%} (strict), {eds / n:.2%} (loose); line acc (loose) {exact / nl:.1%}")
    rn = norm(reference())
    spans = []
    for l in open(D / "align.jsonl", encoding="utf-8"):
        pg = json.loads(l)
        for i, ln in enumerate(pg["lines"]):
            if ln.get("span"):
                spans.append((ln["span"][0], ln["span"][1], f"{Path(pg['image']).stem}/{i}"))
    gaps = [(b0 - a1, where, rn[a1:b0]) for (a0, a1, _), (b0, b1, where) in zip(spans, spans[1:]) if b0 - a1 > 3]
    covered = spans[-1][1] - spans[0][0] if spans else 0
    print(f"reference text skipped between matched lines: {sum(g for g, _, _ in gaps)} chars in {len(gaps)} gaps "
          f"({sum(g for g, _, _ in gaps) / max(1, covered):.2%} of the text the pages cover)")
    for g, where, txt in sorted(gaps, reverse=True)[: a.show]:
        print(f"  {g:5d} chars before {where}: {txt[:90]}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep")
    sub.add_parser("align")
    sub.add_parser("labels")
    sh = sub.add_parser("sheet")
    sh.add_argument("--start", type=int, default=0)
    sh.add_argument("--n", type=int, default=25)
    sh.add_argument("--out", default=str(D / "review.png"))
    sh.add_argument("--font", default="data/fonts/static/NotoSansEthiopic-w400-d100.ttf")
    sub.add_parser("build")
    sc = sub.add_parser("score")
    sc.add_argument("--show", type=int, default=10, help="list the largest gaps")
    a = ap.parse_args()
    {"prep": prep, "align": align, "labels": labels, "sheet": sheet, "build": build, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
