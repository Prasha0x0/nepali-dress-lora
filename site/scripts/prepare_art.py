"""Paintings to web plates: <id>.webp, a small <id>-m.webp, a tall <id>-tall.webp for phones, and smooth depth maps
<id>-depth.webp and <id>-tall-depth.webp (near = white).
use: python prepare_art.py <in dir> <out dir>   (reads <id>.png and <id>-tall.png for the five places)"""
import sys
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageFilter
from transformers import pipeline
src, dst = Path(sys.argv[1]), Path(sys.argv[2]); dst.mkdir(exist_ok=True, parents=True)
pipe = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device="cpu")
def depth(im, size, out):
    d = pipe(im)["predicted_depth"].float().squeeze().numpy()
    d = (d - np.percentile(d, 1)) / (np.percentile(d, 99.5) - np.percentile(d, 1)); d = np.clip(d, 0, 1)
    D = Image.fromarray((d * 255).astype(np.uint8)).resize(size, Image.LANCZOS)
    D.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(2.2)).save(out, quality=88)

for id in ("courtyard", "trail", "terraces", "pass", "highland"):
    im = Image.open(src / f"{id}.png").convert("RGB")
    im = im.crop((0, (im.height - im.width * 9 // 16) // 2, im.width, (im.height + im.width * 9 // 16) // 2))
    depth(im, (768, 432), dst / f"{id}-depth.webp")
    im.resize((2048, 1152), Image.LANCZOS).save(dst / f"{id}.webp", quality=82, method=6)
    im.resize((1280, 720), Image.LANCZOS).save(dst / f"{id}-m.webp", quality=76, method=6)
    tall = Image.open(src / f"{id}-tall.png").convert("RGB")
    depth(tall, (432, 756), dst / f"{id}-tall-depth.webp")
    tall.resize((960, 1680), Image.LANCZOS).save(dst / f"{id}-tall.webp", quality=78, method=6)
    print(id, *[(dst / f"{id}{k}.webp").stat().st_size // 1024 for k in ("", "-m", "-tall")], "kB")
