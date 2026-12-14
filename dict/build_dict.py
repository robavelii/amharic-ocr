"""Build the frozen recognition dictionary (one character per line, PaddleOCR format).

Contents:
  - every assigned, non-combining code point in the Ethiopic block U+1200..U+137F
    (syllables, Ge'ez punctuation, Ge'ez numerals)
  - ASCII digits, Latin letters and printable ASCII punctuation
  - a few typographic extras common in Ethiopian office documents

Space is NOT listed: PaddleOCR adds it with `use_space_char: true`.
Changing this file after recognition training starts means rebuilding the head,
so the output is versioned (amharic_dict_v1.txt) rather than overwritten.

Run:  python3 dict/build_dict.py
"""
import string
import sys
import unicodedata
from pathlib import Path

OUT = Path(__file__).with_name("amharic_dict_v1.txt")

EXTRAS = "«»“”‘’–—…•°±×÷€£¥№₤"


def ethiopic():
    chars = []
    for cp in range(0x1200, 0x1380):
        ch = chr(cp)
        if unicodedata.category(ch) == "Cn":  # unassigned
            continue
        if unicodedata.combining(ch) or unicodedata.category(ch) == "Mn":
            continue  # U+135D..U+135F gemination/vowel-length marks
        chars.append(ch)
    return chars


def main():
    chars = ethiopic()
    chars += list(string.digits)
    chars += list(string.ascii_letters)
    chars += [c for c in string.punctuation]
    chars += list(EXTRAS)

    seen, out = set(), []
    for c in chars:
        if c not in seen and not c.isspace():
            seen.add(c)
            out.append(c)

    if OUT.exists() and OUT.read_text(encoding="utf-8").split("\n")[:-1] != out:
        sys.exit(f"{OUT.name} exists and differs; it is frozen. Write a v2 instead.")
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")

    eth = sum(1 for c in out if 0x1200 <= ord(c) <= 0x137F)
    print(f"wrote {OUT} : {len(out)} entries ({eth} Ethiopic, {len(out) - eth} other)")


if __name__ == "__main__":
    main()
