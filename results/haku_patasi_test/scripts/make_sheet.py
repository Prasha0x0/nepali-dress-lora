"""Labeled contact sheets for a round (with ratings when <round>_rated.csv exists).

usage: make_sheet.py <out_dir> <round> <dest_dir>
One sheet per group, 6 images per row, label under each image.
"""
import sys
import textwrap
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

out, rnd, dest = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
dest.mkdir(parents=True, exist_ok=True)
rated = out / f"{rnd}_rated.csv"
df = pd.read_csv(rated) if rated.exists() else pd.read_csv(out / f"{rnd}_results.csv")
W, LABEL_H, COLS = 256, 74, 6
try:
    font = ImageFont.truetype("arial.ttf", 13)
except OSError:
    font = ImageFont.load_default()
MODEL = {"base": "base SD1.5", "orig": "original LoRA", "ft": "fine-tuned"}

for group, g in df.groupby("group", sort=True):
    g = g.sort_values(["prompt_key", "category", "model_key", "neg_key", "strength", "guidance", "seed"])
    rows = (len(g) + COLS - 1) // COLS
    sheet = Image.new("RGB", (COLS * W, rows * (W + LABEL_H)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (_, r) in enumerate(g.iterrows()):
        x, y = (i % COLS) * W, (i // COLS) * (W + LABEL_H)
        im = Image.open(r["path"]).convert("RGB")
        im.thumbnail((W, W))                              # keep the aspect ratio (512x768 images)
        sheet.paste(im, (x + (W - im.width) // 2, y + (W - im.height) // 2))
        cat = "Newar cat" if "Newar" in str(r["category"]) else "no cat"
        lab = (f"{r['id']} {MODEL[r['model_key']]} | {r['prompt_key']} | {cat} | neg {r['neg_key']} | "
               f"str {r['strength']} g {r['guidance']} seed {r['seed']}")
        if "authentic_1_to_5" in r:
            lab += f" || AUTH {r['authentic_1_to_5']:.1f} Q {r['quality_1_to_5']:.1f} core {int(r['haku_core'])}"
        for k, line in enumerate(textwrap.wrap(lab, 38)[:5]):
            d.text((x + 3, y + W + 2 + 14 * k), line, fill="black", font=font)
    p = dest / f"{rnd}_{group}.jpg"
    sheet.save(p, quality=88)
    print(p)
