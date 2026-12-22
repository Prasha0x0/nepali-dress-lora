"""More paired numbers from a blind test: every score, and the share of images with a high or low authentic score.

python extra_stats.py ../results/v3/test1 > ../results/v3/test1/extra.json
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from blind import SCORES, boot

d = Path(sys.argv[1])
key = list(csv.DictReader(open(d / "KEY.csv", encoding="utf-8")))
fam = {f: {r["id"]: r for r in map(json.loads, (d / f"{f}.jsonl").read_text(encoding="utf-8").splitlines())} for f in ("gpt", "claude")}
val = {(s, k["system"], k["prompt_id"]): np.mean([float(r[k["id"]][s]) for r in fam.values()]) for k in key for s in SCORES}
systems, prompts = sorted({k["system"] for k in key}), sorted({k["prompt_id"] for k in key})
pairs = [("klein_detail", "app_fast"), ("sd15_v3", "app_fast"), ("klein_detail", "sd15_v3")]
out = {"paired_scores": {}, "by_family": {}, "shares": {}}
for a, b in pairs:
    for s in SCORES:
        m, lo, hi = boot([val[s, a, p] - val[s, b, p] for p in prompts])
        out["paired_scores"].setdefault(f"{a} - {b}", {})[s] = [round(float(x), 3) for x in (m, lo, hi)]
    for f, r in fam.items():
        one = {(k["system"], k["prompt_id"]): float(r[k["id"]]["authentic"]) for k in key}
        out["by_family"].setdefault(f"{a} - {b}", {})[f] = [round(float(x), 3) for x in boot([one[a, p] - one[b, p] for p in prompts])]
for s in systems:
    v = np.array([val["authentic", s, p] for p in prompts])
    out["shares"][s] = {"authentic_4_or_more": round(float((v >= 4).mean()), 3), "authentic_2_or_less": round(float((v <= 2).mean()), 3), "sd": round(float(v.std(ddof=1)), 3)}
print(json.dumps(out, indent=1))
