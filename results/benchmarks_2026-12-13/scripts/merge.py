"""Merge blind ratings with the key: merge.py <blind_dir>. Prints means per config and per dress."""
import sys
from pathlib import Path
import pandas as pd

b = Path(sys.argv[1])
key = pd.read_csv(b / "KEY.csv")
sheets = []
for f in sorted((b / "ratings").glob("rater*.csv")):
    s = pd.read_csv(f)
    assert len(s) == len(key), (f, len(s))
    s["rater"] = f.stem
    sheets.append(s)
r = pd.concat(sheets).merge(key, on="id")
for c in ("key_parts_correct_yes_no", "looks_generic_yes_no", "subject_correct_yes_no"):
    r[c] = r[c].astype(str).str.strip().str.lower().eq("yes")
per_img = r.groupby(["id", "config", "prompt", "seed"]).agg(
    authentic=("authentic_1_to_5", "mean"), quality=("quality_1_to_5", "mean"),
    key_parts=("key_parts_correct_yes_no", "mean"), generic=("looks_generic_yes_no", "mean"),
    subject=("subject_correct_yes_no", "mean")).reset_index()
print("raters:", len(sheets))
print("\n== per config (mean of raters, all 7 prompts x 3 seeds)")
print(per_img.groupby("config")[["authentic", "quality", "key_parts", "generic", "subject"]].mean().round(2)
      .sort_values("authentic", ascending=False).to_string())
print("\n== authentic per prompt")
print(per_img.pivot_table(index="prompt", columns="config", values="authentic").round(2).to_string())
from itertools import combinations
from scipy.stats import wilcoxon
base = per_img[per_img.config == "sd15_v2"].set_index(["prompt", "seed"]).authentic
print("\n== paired against sd15_v2 (same prompt and seed)")
for cfg in sorted(set(per_img.config) - {"sd15_v2"}):
    other = per_img[per_img.config == cfg].set_index(["prompt", "seed"]).authentic
    d = (other - base).dropna()
    p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
    print(f"{cfg:16} diff {d.mean():+.2f}  better {int((d > 0).sum())} worse {int((d < 0).sum())} same {int((d == 0).sum())}  p={p:.4f}")
agree = r.pivot_table(index="id", columns="rater", values="authentic_1_to_5")
print("\n== rater agreement (Spearman):")
print(agree.corr(method="spearman").round(2).to_string())
per_img.to_csv(b / "per_image.csv", index=False)
