"""Join the images of each rating batch into 2x2 sheets with the ids. python montage.py blind_dir"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

d = Path(sys.argv[1])
rows = [json.loads(l) for l in (d / "sheet.jsonl").read_text(encoding="utf-8").splitlines()]
(d / "m").mkdir(exist_ok=True)
for b in sorted({r["batch"] for r in rows}):
    mine = [r["id"] for r in rows if r["batch"] == b]
    for part in range(0, len(mine), 4):
        s = Image.new("RGB", (1032, 1592), "white")
        draw = ImageDraw.Draw(s)
        for k, i in enumerate(mine[part:part + 4]):
            x, y = k % 2 * 520, k // 2 * 796
            s.paste(Image.open(d / "img" / f"{i}.jpg"), (x, y + 24))
            draw.text((x + 4, y + 1), i, fill="black", font_size=20)
        s.save(d / "m" / f"b{b:02d}_{'ab'[part // 4]}.jpg", quality=74)
print("sheets:", len(list((d / "m").glob("*.jpg"))))
