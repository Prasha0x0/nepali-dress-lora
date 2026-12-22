"""Blind rating: pack the images, merge the ratings, compare the setups. See results/v3/EVAL_PLAN.md.

  python blind.py pack  --gen ../gen/test --systems a,b,c --prompts eval_prompts.json --out ../blind/test --batch 12
  python blind.py stats --out ../blind/test --ratings gpt.jsonl,claude.jsonl --reference app_fast
"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

SCORES = ["authentic", "parts", "ornaments", "colour_pattern", "wrong_culture", "quality", "follows_prompt"]


def pack(a):
    out = Path(a.out)
    prompts = {p["id"]: p for p in json.loads(Path(a.prompts).read_text(encoding="utf-8"))[a.split]}
    items = [(s, p) for s in a.systems.split(",") for p in prompts]
    missing = [f"{s}/{p}" for s, p in items if not (Path(a.gen) / s / f"{p}.png").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} images are missing, for example {missing[:3]}")
    if (out / "KEY.csv").exists():
        raise SystemExit("This blind set exists. It is never made again.")
    (out / "img").mkdir(parents=True)
    # Two setups can make the same image (klein_lora with strength 0 and klein_detail). It is rated one time.
    first, same = {}, {}
    for s, p in items:
        h = (p, hashlib.sha256(Image.open(Path(a.gen) / s / f"{p}.png").convert("RGB").tobytes()).hexdigest())
        same.setdefault(first.setdefault(h, (s, p)), []).append(s)
    items = list(same)
    rnd = random.Random(a.seed)
    batches = []                                      # one dress for each batch (one reference sheet), setups mixed
    for d in sorted({p["dress"] for p in prompts.values()}):
        mine = [x for x in items if prompts[x[1]]["dress"] == d]
        rnd.shuffle(mine)
        batches += [mine[i:i + a.batch] for i in range(0, len(mine), a.batch)]
    rnd.shuffle(batches)
    items = [x for b in batches for x in b]
    where = [n for n, b in enumerate(batches) for _ in b]
    with open(out / "KEY.csv", "w", newline="", encoding="utf-8") as kf, open(out / "sheet.jsonl", "w", encoding="utf-8") as sf:
        key = csv.writer(kf)
        key.writerow(["id", "system", "prompt_id", "dress", "lang"])
        for n, (s, p) in enumerate(items):
            rid = f"r{n + 1:04d}"
            im = Image.open(Path(a.gen) / s / f"{p}.png").convert("RGB")
            if abs(im.width / im.height - 2 / 3) > 0.01:
                raise SystemExit(f"{s}/{p} does not have the 2:3 shape")
            im.resize((512, 768), Image.LANCZOS).save(out / "img" / f"{rid}.jpg", quality=76)      # no metadata
            for name in same[s, p]:
                key.writerow([rid, name, p, prompts[p]["dress"], prompts[p]["lang"]])
            sf.write(json.dumps({"id": rid, "dress": prompts[p]["dress"], "prompt_en": prompts[p]["meaning_en"], "batch": where[n]}) + "\n")
    rows = [json.loads(l) for l in (out / "sheet.jsonl").read_text(encoding="utf-8").splitlines()]
    for b in range(len(batches)):
        chunk = [r for r in rows if r["batch"] == b]
        (out / f"batch_{b:02d}.txt").write_text(
            "\n".join(f'{r["id"]} | {r["dress"]} | {r["prompt_en"]}' for r in chunk) + "\n", encoding="utf-8")
    print(len(rows), "images,", len(batches), "batches")


def boot(d, n=10_000, seed=0):
    d = np.asarray(d, float)
    m = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), *np.percentile(m, [2.5, 97.5])


def stats(a):
    out = Path(a.out)
    rows_key = list(csv.DictReader(open(out / "KEY.csv", encoding="utf-8")))      # an id can stand for two setups
    key = {r["id"]: r for r in rows_key}
    fam = {}
    for f in a.ratings.split(","):
        rows = [json.loads(l) for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()]
        r = {x["id"]: x for x in rows}
        if len(r) != len(rows) or set(r) != set(key):
            raise SystemExit(f"{f}: {len(rows)} rows, {len(set(key) - set(r))} missing, {len(set(r) - set(key))} unknown")
        fam[Path(f).stem] = r
    systems = sorted({k["system"] for k in rows_key})
    dresses = ["all"] + sorted({k["dress"] for k in key.values()})
    val = {}                                                   # (score, system, prompt) -> mean over the families
    for k in rows_key:
        for s in SCORES:
            val[s, k["system"], k["prompt_id"]] = np.mean([float(r[k["id"]][s]) for r in fam.values()])
    pd = {k["prompt_id"]: k["dress"] for k in key.values()}
    ids = {d: sorted(p for p in pd if d in ("all", pd[p])) for d in dresses}
    ids |= {f"lang {l}": sorted({k["prompt_id"] for k in key.values() if k["lang"] == l}) for l in ("en", "ne", "mix")}
    res = {"means": {}, "paired": {}, "agreement": {}}
    for d, pp in ids.items():
        res["means"][d] = {s: {x: round(float(np.mean([val[x, s, p] for p in pp])), 3) for x in SCORES} for s in systems}
    pairs = [(s, a.reference) for s in systems if s != a.reference] + [tuple(x.split("-")) for x in a.pairs.split(",") if x]
    for s, ref in pairs:
        res["paired"][f"{s} - {ref}"] = {}
        for d, pp in ids.items():
            m, lo, hi = boot([val["authentic", s, p] - val["authentic", ref, p] for p in pp])
            res["paired"][f"{s} - {ref}"][d] = {"diff": round(m, 3), "ci95": [round(lo, 3), round(hi, 3)], "n": len(pp)}
    if len(fam) == 2:
        from scipy.stats import spearmanr
        x, y = fam.values()
        res["agreement"] = {s: round(float(spearmanr([float(x[i][s]) for i in key], [float(y[i][s]) for i in key]).statistic), 3)
                            for s in ("authentic", "quality")}
        res["family_means"] = {f: {s: round(float(np.mean([float(r[k["id"]]["authentic"]) for k in rows_key if k["system"] == s])), 3)
                                   for s in systems} for f, r in fam.items()}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pack", "stats"])
    ap.add_argument("--gen")
    ap.add_argument("--systems")
    ap.add_argument("--prompts", default="eval_prompts.json")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--ratings")
    ap.add_argument("--reference", default="app_fast")
    ap.add_argument("--pairs", default="", help="more pairs, for example klein_lora-klein_detail")
    a = ap.parse_args()
    {"pack": pack, "stats": stats}[a.cmd](a)
