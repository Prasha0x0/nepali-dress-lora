"""Contact sheet: one row per prompt, one column per system. python contact.py out.jpg cell_width dir1 dir2 ... [--ids a,b]"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

args = [x for x in sys.argv[1:] if not x.startswith("--ids=")]
only = next((x[6:].split(",") for x in sys.argv[1:] if x.startswith("--ids=")), None)
out, cell, dirs = args[0], int(args[1]), [Path(d) for d in args[2:]]
ids = sorted({p.stem for d in dirs for p in d.glob("*.png")})
ids = [i for i in ids if not only or any(i.startswith(o) for o in only)]
h = cell * 3 // 2
sheet = Image.new("RGB", (cell * len(ids), (h + 14) * len(dirs)), "white")
draw = ImageDraw.Draw(sheet)
for r, d in enumerate(dirs):
    for c, i in enumerate(ids):
        draw.text((c * cell + 2, r * (h + 14) + 1), f"{d.name} {i}"[:cell // 6], fill="black")
        if (d / f"{i}.png").exists():
            im = Image.open(d / f"{i}.png").convert("RGB")
            im.thumbnail((cell, h))
            sheet.paste(im, (c * cell, r * (h + 14) + 14))
sheet.save(out, quality=80)
