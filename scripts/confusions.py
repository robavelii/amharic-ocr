"""Most frequent character errors from eval_rec.py --out files (the plan's error review).

    python scripts/confusions.py runs/long2/eval_fidel.tsv [--type handwritten] [--top 30]

Counts substitutions (truth -> predicted), deletions (truth -> nothing) and insertions
(nothing -> predicted) from a character-level alignment of each line.
"""
import argparse
import csv
import difflib
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tsv")
    ap.add_argument("--type", help="only lines of this type (typed, handwritten, synthetic)")
    ap.add_argument("--top", type=int, default=30)
    a = ap.parse_args()
    subs, dels, ins = Counter(), Counter(), Counter()
    chars = lines = 0
    with open(a.tsv, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if a.type and r["type"] != a.type:
                continue
            t, p = r["truth"], r["pred"]
            lines += 1
            chars += len(t)
            for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, t, p, autojunk=False).get_opcodes():
                if op == "replace":
                    for k in range(max(i2 - i1, j2 - j1)):
                        tc = t[i1 + k] if i1 + k < i2 else ""
                        pc = p[j1 + k] if j1 + k < j2 else ""
                        if tc and pc:
                            subs[(tc, pc)] += 1
                        elif tc:
                            dels[tc] += 1
                        else:
                            ins[pc] += 1
                elif op == "delete":
                    dels.update(t[i1:i2])
                elif op == "insert":
                    ins.update(p[j1:j2])
    total = sum(subs.values()) + sum(dels.values()) + sum(ins.values())
    show = lambda c: "space" if c == " " else c
    print(f"{lines} lines, {chars} chars, {total} char errors "
          f"({sum(subs.values())} substituted, {sum(dels.values())} missed, {sum(ins.values())} extra)"
          + (f", type {a.type}" if a.type else ""))
    print(f"top substitutions (truth -> read as):")
    for (tc, pc), n in subs.most_common(a.top):
        print(f"  {show(tc)} -> {show(pc)}  {n}")
    print("most missed: " + ", ".join(f"{show(c)} {n}" for c, n in dels.most_common(12)))
    print("most added:  " + ", ".join(f"{show(c)} {n}" for c, n in ins.most_common(12)))


if __name__ == "__main__":
    main()
