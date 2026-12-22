"""Paintings to web plates: <id>.webp, a small <id>-m.webp and a smooth depth map <id>-depth.webp (near = white).
use: python prepare_art.py <in dir> <out dir>   (reads <id>.png for the five places)"""
import sys
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageFilter
from transformers import pipeline
src, dst = Path(sys.argv[1]), Path(sys.argv[2]); dst.mkdir(exist_ok=True, parents=True)
pipe = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device="cpu")
for id in ("courtyard", "trail", "terraces", "pass", "highland"):
    f = src / f"{id}.png"
    if not f.exists(): print("no", id); continue
    im = Image.open(f).convert("RGB")
    d = pipe(im)["predicted_depth"].float().squeeze().numpy()
    d = (d - np.percentile(d, 1)) / (np.percentile(d, 99.5) - np.percentile(d, 1)); d = np.clip(d, 0, 1)
    D = Image.fromarray((d * 255).astype(np.uint8)).resize((768, 432), Image.LANCZOS)
    D = D.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(2.2))
    D.save(dst / f"{id}-depth.webp", quality=88)
    big = im.resize((2048, 1152), Image.LANCZOS)
    big.save(dst / f"{id}.webp", quality=80, method=6)
    im.resize((1280, 720), Image.LANCZOS).save(dst / f"{id}-m.webp", quality=76, method=6)
    print(id, (dst / f"{id}.webp").stat().st_size, (dst / f"{id}-m.webp").stat().st_size)
