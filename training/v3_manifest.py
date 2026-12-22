"""Turn metadata.jsonl of the v3 dataset into the training manifest for klein and SD 1.5.

python v3_manifest.py metadata.jsonl images_dir out.jsonl [--steps 3000] [--max-repeat 40]
Each photo gets its captions in English (two times), Nepali, and short name-only captions in English, Devanagari and
romanized Nepali, so that the name alone also learns the dress. Only the split "train" is used.
Prints the shares of the dresses: equal, but no photo is shown more often than --max-repeat (on average).
"""
import argparse
import collections
import json
from pathlib import Path

from PIL import Image

NAMES = {"haku_patasi": ("haku patasi", "हाकुपटासी"), "gunyu_cholo": ("gunyu cholo", "गुन्यूचोलो"), "bakkhu": ("bakkhu", "बख्खु")}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("meta")
    ap.add_argument("images")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--max-repeat", type=float, default=40)
    ap.add_argument("--min-side", type=int, default=400)
    a = ap.parse_args()
    rows, skipped = [], collections.Counter()
    for l in Path(a.meta).read_text(encoding="utf-8").splitlines():
        m = json.loads(l)
        if m.get("split", "train") != "train" or m["dress"] not in NAMES:
            skipped[f"{m.get('split')}/{m['dress']}"] += 1
            continue
        f = Path(a.images) / m["file_name"]
        with Image.open(f) as im:
            if min(im.size) < a.min_side:
                skipped["small"] += 1
                continue
        en, ne = NAMES[m["dress"]]
        caps = [m["caption_en"], m["caption_en"], f"photo of a woman wearing {en}", f"{en} lagayeki mahila"]
        if m.get("caption_ne"):
            caps += [m["caption_ne"], f"{ne} लगाएकी महिला"]
        rows.append({"id": str(m["id"]), "file": m["file_name"], "dress": m["dress"], "captions": caps,
                     "captions_sd": [m["caption_en"], m["caption_en"], f"photo of a woman wearing {en}"]})
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("ids are not unique")
    n = collections.Counter(r["dress"] for r in rows)
    want = {d: 1 / len(n) for d in n}
    cap = {d: n[d] * a.max_repeat / a.steps for d in n}                 # largest share that keeps the repeats low
    share = {d: min(want[d], cap[d]) for d in n}
    free = 1 - sum(share.values())
    room = [d for d in n if share[d] < cap[d]]
    for d in room:                                                       # the rest goes to the dresses with many photos
        share[d] += free * n[d] / sum(n[x] for x in room)
    tot = sum(share.values())
    share = {d: round(s / tot, 3) for d, s in share.items()}
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print("skipped", dict(skipped))
    print({d: f"{n[d]} photos, {share[d] * a.steps / n[d]:.0f} views each" for d in n})
    print("SHARES", json.dumps(share))
