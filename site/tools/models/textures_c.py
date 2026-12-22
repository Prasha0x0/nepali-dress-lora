"""Small helper texture: a string of round glass beads for a thin tube (v runs along the string, 4 beads in one tile)."""
import os
import sys

import numpy as np
from PIL import Image


def main(out, n=256):
    os.makedirs(out, exist_ok=True)
    v = (np.arange(n) + 0.5) / n * 4
    x = 2 * (v % 1) - 1
    h = np.sqrt(np.clip(1 - np.abs(x) ** 2.2, 0, 1))
    tone = np.array([1.0, 0.86, 0.95, 0.80])[(v.astype(int)) % 4]
    c = (0.16 + 0.84 * h ** 1.3) * tone
    d = np.gradient(h) * n / 4 / 2 * 0.9
    nz = 1 / np.sqrt(1 + d ** 2)
    # image row 0 is v = 1: flip
    col = np.repeat(np.repeat((c * 255)[::-1, None, None], 64, 1), 3, 2)
    nor = np.stack([np.full(n, 0.5), 0.5 - 0.5 * d * nz, 0.5 + 0.5 * nz], -1)[::-1, None].repeat(64, 1) * 255
    rough = np.repeat(((0.12 + 0.6 * (1 - h) ** 2) * 255)[::-1, None], 64, 1)
    Image.fromarray(col.astype(np.uint8)).save(f"{out}/beads_color.png")
    Image.fromarray(nor.astype(np.uint8)).save(f"{out}/beads_normal.png")
    Image.fromarray(rough.astype(np.uint8)).save(f"{out}/beads_rough.png")


if __name__ == "__main__":
    main(sys.argv[1])
