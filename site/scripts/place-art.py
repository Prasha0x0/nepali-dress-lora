"""Plain stand-in plates (a graded sky, ridges and a floor), used only until the painted plates exist."""
import sys, numpy as np
from pathlib import Path
from PIL import Image
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
W, H = 1280, 720
rng = np.random.default_rng(3)
SETS = {"courtyard": ("#2b2546", "#c98a86", "#5a3a34"), "trail": ("#cfa9b4", "#f4d3b0", "#7d8a66"), "terraces": ("#a9cfe6", "#f3f0dc", "#93a352"),
        "pass": ("#5d6a92", "#d8c9c9", "#6d7a78"), "highland": ("#22386e", "#b9b4d8", "#c4d2ee")}
h = lambda s: np.array([int(s[i:i + 2], 16) for i in (1, 3, 5)], float)
y, x = np.mgrid[0:H, 0:W]; v = y / H; u = x / W
for k, (a, b, c) in SETS.items():
    a, b, c = map(h, (a, b, c)); t = np.clip(v / .55, 0, 1)[..., None]
    im = a * (1 - t) + b * t; d = np.zeros((H, W))
    for i in range(6):
        base = .34 + i * .055; f = rng.uniform(1, 3, 5) * (i + 1.5); p = rng.uniform(0, 6, 5)
        r = base - sum(np.sin(u * f[j] * 6.28 + p[j]) * .035 / (j + 1) for j in range(5)) * (1.2 - i * .15)
        m = v > r; im[m] = (b * (1 - i / 6) + (c * .75) * (i / 6)); d[m] = .05 + i * .06
    m = v > .62; g = np.clip((v - .62) / .38, 0, 1); im[m] = (c * (1.05 - .35 * g)[..., None])[m]; d[m] = (.4 + .6 * g)[m]
    im = np.clip(im + rng.normal(0, 3, (H, W, 1)), 0, 255).astype(np.uint8)
    Image.fromarray(im).save(out / f"{k}.webp", quality=80); Image.fromarray(im).save(out / f"{k}-m.webp", quality=70)
    Image.fromarray((d * 255).astype(np.uint8)).resize((640, 360)).save(out / f"{k}-depth.webp", quality=85)
