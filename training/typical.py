"""One sheet for each dress: the best, the middle and the worst image of each setup, by the fixed rule in EVAL_PLAN.md.

python typical.py ../results/v3/test1 ../blind/test1/img ../results/v3/test1
Order: mean authentic score of the two families, then mean quality, then prompt id. Middle = position 12 of 24.
"""
import csv
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

res, img, out = map(Path, sys.argv[1:4])
key = list(csv.DictReader(open(res / "KEY.csv", encoding="utf-8")))
fam = [{r["id"]: r for r in map(json.loads, (res / f"{f}.jsonl").read_text(encoding="utf-8").splitlines())} for f in ("gpt", "claude")]
mean = lambda i, s: sum(float(r[i][s]) for r in fam) / len(fam)
rows, W, H = [], 256, 384
for dress in sorted({k["dress"] for k in key}):
    systems = ["app_fast", "sd15_v3", "klein_detail"]
    sheet = Image.new("RGB", (3 * W + 40, len(systems) * (H + 22)), "white")
    draw = ImageDraw.Draw(sheet)
    for y, s in enumerate(systems):
        mine = sorted((k for k in key if k["dress"] == dress and k["system"] == s),
                      key=lambda k: (-mean(k["id"], "authentic"), -mean(k["id"], "quality"), k["prompt_id"]))
        for x, (name, k) in enumerate(zip(("best", "middle", "worst"), (mine[0], mine[len(mine) // 2 - 1], mine[-1]))):
            a = mean(k["id"], "authentic")
            sheet.paste(Image.open(img / f"{k['id']}.jpg").resize((W, H), Image.LANCZOS), (x * (W + 20), y * (H + 22) + 20))
            draw.text((x * (W + 20) + 2, y * (H + 22) + 4), f"{s}  {name}  {a:.1f}  {k['prompt_id']}", fill="black")
            rows.append({"dress": dress, "setup": s, "place": name, "prompt_id": k["prompt_id"], "authentic": a, "quality": mean(k["id"], "quality")})
    sheet.save(out / f"typical_{dress}.jpg", quality=80)
(out / "typical.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
print(len(rows), "images")
