"""Download the federal proclamations listed on the Federal Justice and Law Institute's
National Laws Center (fjli.gov.et, "Proclamations (375)"). Official legislative texts:
not protected by copyright (Proclamation 410/2004 Art. 5(b)); see docs/real_data_sources.md.

    python scripts/fetch_proclamations.py --out data/real/proclamations

Writes <out>/pdf/<row>_<proclamation no>.pdf and <out>/index.tsv (row, title, year E.C.,
number, file, url). A pause after each request, few parallel requests (--workers); files
already present are skipped.
"""
import argparse
import html
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://fjli.gov.et/Tedocs/"
LIST = BASE + "E83CP.php"
UA = {"User-Agent": "amharic-ocr-research/0.1 (public law text collection)"}


def get(url, timeout=120):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/real/proclamations")
    ap.add_argument("--pause", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many rows (testing)")
    ap.add_argument("--workers", type=int, default=1, help="parallel downloads (keep small: a public server)")
    a = ap.parse_args()
    out = Path(a.out); (out / "pdf").mkdir(parents=True, exist_ok=True)
    page = get(LIST).decode("utf-8", "replace")
    rows = re.findall(r"<tr><td>(\d+)</td><td>(.*?)</td><td>(.*?)</td><td>(.*?)</td><td><a href='([^']+)'", page, re.S)
    print(f"{len(rows)} rows listed", file=sys.stderr)
    idx, todo = [], []
    for n, title, year, num, href in rows[: a.limit or None]:
        title = re.sub(r"\s+", " ", html.unescape(title)).strip()
        num = re.sub(r"\W+", "-", num.strip()) or "x"
        f = out / "pdf" / f"{int(n):03d}_{num}.pdf"
        url = BASE + urllib.parse.quote(html.unescape(href))
        idx.append(f"{n}\t{title}\t{year.strip()}\t{num}\t{f.name}\t{url}\n")
        if not (f.exists() and f.stat().st_size > 0):
            todo.append((n, num, f, url))

    def fetch(item):
        n, num, f, url = item
        try:
            data = get(url)
            if not data.startswith(b"%PDF"):
                raise ValueError(f"not a PDF ({data[:20]!r})")
            tmp = f.with_suffix(".part"); tmp.write_bytes(data); tmp.replace(f)
            return None
        except Exception as e:  # keep going; the index records what was listed
            return f"row {n} ({num}): {e}"
        finally:
            time.sleep(a.pause)

    with ThreadPoolExecutor(a.workers) as ex:
        errs = [e for e in ex.map(fetch, todo) if e]
    for e in errs:
        print(e, file=sys.stderr)
    ok, fail, skip = len(todo) - len(errs), len(errs), len(idx) - len(todo)
    (out / "index.tsv").write_text("row\ttitle\tyear_ec\tnumber\tfile\turl\n" + "".join(idx), encoding="utf-8")
    print(f"downloaded {ok}, already had {skip}, failed {fail}", file=sys.stderr)


if __name__ == "__main__":
    main()
