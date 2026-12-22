"""Drop photos by id prefix and repeat rows in which the dress is large (portrait or square photo), so that wide group photos
count half. python weight_rows.py in.jsonl images out.jsonl drop1,drop2,..."""
import collections
import json
import sys
from pathlib import Path

from PIL import Image

src, images, out, drop = sys.argv[1], Path(sys.argv[2]), sys.argv[3], tuple(x for x in sys.argv[4].split(",") if x)
rows, n = [], collections.Counter()
for l in Path(src).read_text(encoding="utf-8").splitlines():
    r = json.loads(l)
    if r["id"].startswith(drop):
        n["dropped", r["dress"]] += 1
        continue
    w, h = Image.open(images / r["file"]).size
    k = 2 if w <= h * 1.05 else 1
    rows += [r] * k
    n["large" if k == 2 else "wide", r["dress"]] += 1
Path(out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
for k, v in sorted(n.items()):
    print(k, v)
