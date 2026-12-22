"""Copy saved denoising steps into the site: PNG steps and runs.json in, WebP and src/data/denoise-runs.json out.
use: python scripts/import_denoise.py <folder with runs.json>"""
import json, sys
from pathlib import Path
from PIL import Image
src, site = Path(sys.argv[1]), Path(__file__).resolve().parent.parent
runs = json.load(open(src / "runs.json", encoding="utf-8")); NAME = {"haku-patasi": "Haku Patasi", "gunyu-cholo": "Gunyu Cholo", "bakkhu": "Bakkhu"}
keep = ["id", "lang", "dress", "seed", "prompt", "sent", "negative", "model", "guidance", "width", "height", "steps", "says"]
out = []
for r in runs:
    d = site / "src/assets/denoise" / r["id"]; d.mkdir(parents=True, exist_ok=True)
    for f in [f"x_{k}" for k in range(len(r["steps"]) + 1)] + [f"x0_{k + 1}" for k in range(len(r["steps"]))]:
        Image.open(src / r["id"] / f"{f}.png").convert("RGB").save(d / f"{f}.webp", quality=84, method=6)
    out.append({k: (NAME.get(r[k], r[k]) if k == "dress" else r[k]) for k in keep if k in r})
json.dump(out, open(site / "src/data/denoise-runs.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(out), "runs", sum(f.stat().st_size for f in (site / "src/assets/denoise").rglob("*.webp")) // 1024, "kB")
