"""Merge 3 blind rater sheets with the key and the job parameters; print results per setting.

usage: merge_haku.py <out_dir> <round> <ratings_dir>
writes <out_dir>/<round>_rated.csv and <out_dir>/<round>_summary.txt
"""
import sys
from pathlib import Path

import pandas as pd

out, rnd, rdir = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
YN = ["single_woman_yes_no", "black_sari_yes_no", "red_border_yes_no", "newari_details_yes_no",
      "newari_hair_yes_no", "generic_or_wrong_yes_no", "white_background_yes_no"]
NUM = ["authentic_1_to_5", "quality_1_to_5"]
key = pd.read_csv(out / f"{rnd}_blind_KEY.csv")
jobs = pd.read_csv(out / f"{rnd}_results.csv")
blank_ids = set(key["blind_id"])

sheets = []
for n in (1, 2, 3):
    s = pd.read_csv(rdir / f"rater{n}_{rnd}.csv")
    assert set(s["id"]) == blank_ids and len(s) == len(blank_ids), f"rater{n}: ids do not match the sheet"
    for c in YN:
        s[c] = s[c].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
        assert s[c].notna().all(), f"rater{n}: {c} must be yes or no"
    for c in NUM:
        s[c] = pd.to_numeric(s[c], errors="raise")
        assert s[c].between(1, 5).all(), f"rater{n}: {c} out of range"
    s["rater"] = n
    sheets.append(s)
allr = pd.concat(sheets)

agg = allr.groupby("id").agg({**{c: "mean" for c in NUM}, **{c: "mean" for c in YN}})
for c in YN:
    agg[c] = (agg[c] >= 0.5).astype(int)          # majority of 3 raters
agg["notes"] = allr.sort_values("rater").groupby("id")["notes"].apply(
    lambda x: " | ".join(f"{i + 1}: {t}" for i, t in enumerate(x.astype(str))))
agg = agg.reset_index().rename(columns={"id": "blind_id"}).merge(key, on="blind_id").merge(jobs, on="id")
agg["haku_core"] = agg["black_sari_yes_no"] * agg["red_border_yes_no"]
agg.to_csv(out / f"{rnd}_rated.csv", index=False)

lines = []
piv = allr.pivot(index="id", columns="rater", values="authentic_1_to_5")
lines.append("rater agreement (authentic): spearman " + ", ".join(
    f"{a}-{b} {piv[a].rank().corr(piv[b].rank()):.2f}" for a, b in ((1, 2), (1, 3), (2, 3))) +
    "; exact " + ", ".join(f"{a}-{b} {(piv[a] == piv[b]).mean():.0%}" for a, b in ((1, 2), (1, 3), (2, 3))))
cols = ["authentic_1_to_5", "quality_1_to_5", "haku_core", "single_woman_yes_no", "newari_details_yes_no",
        "newari_hair_yes_no", "generic_or_wrong_yes_no", "white_background_yes_no"]
if "height" not in agg:
    agg["height"] = 512
agg["height"] = agg["height"].fillna(512).astype(int)
setting = ["group", "prompt_key", "category", "model_key", "neg_key", "strength", "guidance", "height"]
tab = agg.groupby(setting)[cols].mean().round(2)
tab.insert(0, "n", agg.groupby(setting).size())
tab = tab.sort_values(["authentic_1_to_5", "haku_core"], ascending=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 200)
lines += ["", "per setting (sorted by authentic):", tab.to_string()]
for f in ("model_key", "prompt_key", "category", "neg_key"):
    t = agg.groupby(f)[["authentic_1_to_5", "haku_core", "quality_1_to_5"]].mean().round(2)
    lines += ["", f"by {f}:", t.to_string()]
txt = "\n".join(lines)
(out / f"{rnd}_summary.txt").write_text(txt, encoding="utf-8")
print(txt)
