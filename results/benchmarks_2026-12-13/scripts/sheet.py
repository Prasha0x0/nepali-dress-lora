"""Comparison sheet: rows = setups, columns = prompts (one seed), with blind scores: sheet.py <bench_dir> <seed> <out.jpg>"""
import sys
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw

b, seed, out = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
scores = pd.read_csv(b / "blind" / "per_image.csv")
rows = [("sd15_v2", "SD 1.5 + v2 (current app)"), ("sd15_v2_hyper8", "SD 1.5 + v2 + Hyper-SD 8 steps"),
        ("klein4b", "FLUX.2 klein 4B (no training)"), ("zimage_turbo", "Z-Image Turbo (no training)")]
cols = ["haku_t1", "newar", "chaubandi_cholo", "gunyu_cholo", "tharu", "daura_suruwal", "dhaka_topi"]
w, h, lw, head, foot = 200, 300, 170, 22, 18
sheet = Image.new("RGB", (lw + w * len(cols), head + (h + foot) * len(rows)), "white")
d = ImageDraw.Draw(sheet)
for j, c in enumerate(cols):
    d.text((lw + j * w + 4, 5), c, fill="black")
for i, (cfg, label) in enumerate(rows):
    y = head + i * (h + foot)
    d.text((4, y + h // 2), label, fill="black")
    for j, c in enumerate(cols):
        im = Image.open(b / "out_l4" / cfg / f"{c}_s{seed}.png").convert("RGB").resize((w, h))
        sheet.paste(im, (lw + j * w, y))
        s = scores[(scores.config == cfg) & (scores.prompt == c) & (scores.seed == seed)].authentic
        d.text((lw + j * w + 4, y + h + 3), f"authentic {s.iloc[0]:.1f}" if len(s) else "", fill="black")
sheet.save(out, quality=88)
print("saved", out, sheet.size)
