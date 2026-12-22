"""Reference sheets for the raters: 8 checked real photos for each dress. python refs_sheet.py manifest images outdir"""
import json
import sys
from pathlib import Path

from PIL import Image

man, images, out = map(Path, sys.argv[1:4])
rows = [json.loads(l) for l in man.read_text(encoding="utf-8").splitlines()]
out.mkdir(parents=True, exist_ok=True)
for d in ("haku_patasi", "gunyu_cholo", "bakkhu"):
    mine = sorted((r for r in rows if r["dress"] == d), key=lambda r: (-r.get("quality", 3), r["id"]))[:8]
    s = Image.new("RGB", (4 * 230, 2 * 340), "white")
    for k, r in enumerate(mine):
        im = Image.open(images / r["file"]).convert("RGB")
        im.thumbnail((226, 336))
        s.paste(im, (k % 4 * 230, k // 4 * 340))
    s.save(out / f"ref_{d}.jpg", quality=78)
    print(d, len(mine))
