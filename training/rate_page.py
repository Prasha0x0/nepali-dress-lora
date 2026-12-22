"""Build the self-contained rating page for a person who knows the dresses, from the blind test set.

python rate_page.py ../blind/test --systems app_fast,klein_detail,klein_lora --per-dress 5 --out rate.html
The same prompts are shown for each setup, in random order. The page does not name the setups; the key stays in KEY.csv.
"""
import argparse
import base64
import csv
import io
import json
import random
from pathlib import Path

from PIL import Image

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("blind")
    ap.add_argument("--systems", required=True)
    ap.add_argument("--per-dress", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--template", default="rate_template.html")
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    d, rnd, systems = Path(a.blind), random.Random(a.seed), a.systems.split(",")
    key = list(csv.DictReader(open(d / "KEY.csv", encoding="utf-8")))
    items = []
    for dress in sorted({k["dress"] for k in key}):
        prompts = sorted({k["prompt_id"] for k in key if k["dress"] == dress})
        chosen = set(rnd.sample(prompts, a.per_dress))
        items += [k for k in key if k["prompt_id"] in chosen and k["system"] in systems]
    items = list({k["id"]: k for k in items}.values())      # two setups can share an image: show it one time
    rnd.shuffle(items)
    data = []
    for k in items:
        b = io.BytesIO()
        Image.open(d / "img" / f"{k['id']}.jpg").convert("RGB").save(b, "JPEG", quality=80)
        data.append({"id": k["id"], "dress": k["dress"], "src": "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()})
    page = Path(a.template).read_text(encoding="utf-8")
    if page.count("/*DATA*/") != 1:
        raise SystemExit("The template must have exactly one /*DATA*/")
    Path(a.out).write_text(page.replace("/*DATA*/", json.dumps(data)), encoding="utf-8")
    print(len(data), "images,", round(Path(a.out).stat().st_size / 1e6, 1), "MB")
