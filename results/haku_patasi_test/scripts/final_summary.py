"""Combine the rated rounds into one table of settings and copy the evidence to the project.

usage: final_summary.py <out_dir> <dest_dir> <round> [<round> ...]
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

out, dest, rounds = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
dest.mkdir(parents=True, exist_ok=True)
(dest / "sheets").mkdir(exist_ok=True)
frames = []
for r in rounds:
    d = pd.read_csv(out / f"{r}_rated.csv")
    d["round"] = r
    if "height" not in d:
        d["height"] = 512
    frames.append(d)
    shutil.copy(out / f"{r}_rated.csv", dest / f"{r}_rated.csv")
    shutil.copy(out / f"{r}_summary.txt", dest / f"{r}_summary.txt")
    for s in (out / "sheets").glob(f"{r}_*.jpg"):
        shutil.copy(s, dest / "sheets" / s.name)
allr = pd.concat(frames, ignore_index=True)
allr["height"] = allr["height"].fillna(512).astype(int)
keys = ["round", "prompt_key", "category", "model_key", "neg_key", "strength", "guidance", "height"]
cols = {"authentic_1_to_5": "authentic", "quality_1_to_5": "quality", "haku_core": "black+red_border",
        "newari_details_yes_no": "newari_details", "generic_or_wrong_yes_no": "generic",
        "white_background_yes_no": "white_bg", "single_woman_yes_no": "one_woman"}
t = allr.groupby(keys)[list(cols)].mean().rename(columns=cols).round(2)
t.insert(0, "n", allr.groupby(keys).size())
t = t.sort_values(["authentic", "quality"], ascending=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)
txt = "All rated settings, best first (mean of 3 blind AI raters; yes/no columns = share of images):\n\n"
txt += t.to_string()
(dest / "all_settings.txt").write_text(txt, encoding="utf-8")
print(t.head(12).to_string())
print("images rated:", len(allr))
