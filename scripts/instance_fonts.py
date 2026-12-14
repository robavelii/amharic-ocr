"""Cut static instances out of variable Ethiopic fonts so the renderer gets real
weight/width variety (Pillow draws only the default instance of a VF file).

    python scripts/instance_fonts.py data/fonts
"""
import sys
from pathlib import Path

from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

INSTANCES = [(w, wd) for w in (300, 400, 500, 700, 900) for wd in (75, 100)]

root = Path(sys.argv[1])
out = root / "static"
out.mkdir(exist_ok=True)
for vf in sorted(root.glob("*-VF.ttf")):
    axes = {a.axisTag: (a.minValue, a.maxValue) for a in TTFont(vf)["fvar"].axes}
    for wght, wdth in INSTANCES:
        loc = {}
        if "wght" in axes:
            loc["wght"] = min(max(wght, axes["wght"][0]), axes["wght"][1])
        if "wdth" in axes:
            loc["wdth"] = min(max(wdth, axes["wdth"][0]), axes["wdth"][1])
        dst = out / f"{vf.stem.replace('-VF', '')}-w{int(loc.get('wght', 400))}-d{int(loc.get('wdth', 100))}.ttf"
        if dst.exists():
            continue
        inst = instantiateVariableFont(TTFont(vf), loc)
        inst.save(dst)
    vf.rename(vf.with_suffix(".ttf.vf"))  # keep the source but hide it from the renderer
print(f"{len(list(out.glob('*.ttf')))} static instances in {out}")
