"""Merge the v3 set with the checked Kaggle and web photos (v0). A v0 photo that looks like a test photo or like a v3
photo is left out (perceptual hash). python merge_sets.py v3_dir v3_manifest.jsonl v0.jsonl v0_images out_dir out.jsonl"""
import collections
import json
import shutil
import sys
from pathlib import Path

from PIL import Image


def dhash(path):
    im = Image.open(path).convert("L").resize((17, 16), Image.BICUBIC)
    p = im.tobytes()
    return sum((p[r * 17 + c] > p[r * 17 + c + 1]) << (r * 16 + c) for r in range(16) for c in range(16))


v3, man, v0, v0img, out, outman = map(Path, sys.argv[1:7])
load = lambda f: [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()]
meta = load(v3 / "metadata.jsonl")
known = [(dhash(v3 / m["file_name"]), m["split"]) for m in meta]
out.mkdir(parents=True, exist_ok=True)
rows, count = [], collections.Counter()
for r in load(man):
    dst = f"{r['id']}{Path(r['file']).suffix}"
    shutil.copy(v3 / r["file"], out / dst)
    rows.append({**r, "file": dst})
    count["v3", r["dress"]] += 1
for r in load(v0):
    h = dhash(v0img / r["file"])
    near = [s for k, s in known if bin(h ^ k).count("1") <= 40]
    if near:
        count["left out: like a " + near[0] + " photo", r["dress"]] += 1
        continue
    known.append((h, "v0"))
    shutil.copy(v0img / r["file"], out / r["file"])
    rows.append(r)
    count["v0", r["dress"]] += 1
outman.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
for k, v in sorted(count.items()):
    print(k, v)
