"""Blind sets and merged ratings for the v1 vs v2 tests.

usage:
  blind_v2.py build <out_dir> <test> haku|dress      -> blind_<test>/, rating_sheet_blank.csv, <test>_KEY.csv
  blind_v2.py merge <out_dir> <test> haku|dress <ratings_dir>  -> <test>_rated.csv and printed tables
<out_dir>/<test>_results.csv must have the job columns and a 'path' column (the image, absolute or relative to
<out_dir>). colab_eval_v2.py writes this file; its older versions had the name in a 'file' column.
"""
import csv
import random
import shutil
import sys
from pathlib import Path

LABELS = {"newar": "Newar dress (Haku Patasi)", "tharu": "Tharu traditional dress", "dhaka_topi": "Dhaka topi (cap)",
          "chaubandi_cholo": "Chaubandi Cholo (women)", "gunyu_cholo": "Gunyu Cholo (women)",
          "daura_suruwal": "Daura Suruwal (men)"}
SHEETS = {
    "haku": ["id", "single_woman_yes_no", "black_sari_yes_no", "red_border_yes_no", "newari_details_yes_no",
             "newari_hair_yes_no", "generic_or_wrong_yes_no", "white_background_yes_no", "authentic_1_to_5",
             "quality_1_to_5", "notes"],
    "dress": ["id", "requested_dress", "authentic_1_to_5", "key_parts_correct_yes_no", "looks_generic_yes_no",
              "subject_correct_yes_no", "quality_1_to_5", "notes"],
}


def image_path(out, row):
    return out / (row.get("path") or row["file"])      # an absolute path stays as it is


def build(out, test, kind):
    rows = list(csv.DictReader((out / f"{test}_results.csv").open(encoding="utf-8")))
    blind = out / f"blind_{test}"
    shutil.rmtree(blind, ignore_errors=True)
    blind.mkdir()
    random.Random(f"v2-{test}").shuffle(rows)
    cols = SHEETS[kind]
    with (out / f"{test}_KEY.csv").open("w", newline="", encoding="utf-8") as fk, \
            (blind / "rating_sheet_blank.csv").open("w", newline="", encoding="utf-8") as fs:
        wk, ws = csv.writer(fk), csv.writer(fs)
        wk.writerow(["blind_id", "id"])
        ws.writerow(cols)
        for i, r in enumerate(rows, 1):
            bid = f"{test}_b{i:03d}"
            shutil.copy(image_path(out, r), blind / f"{bid}.png")
            wk.writerow([bid, r["id"]])
            extra = [LABELS[r["category"]]] if kind == "dress" else []
            ws.writerow([bid] + extra + [""] * (len(cols) - 1 - len(extra)))
    print(f"{len(rows)} images in {blind}")


def merge(out, test, kind, rdir):
    import pandas as pd
    cols = SHEETS[kind]
    yn = [c for c in cols if c.endswith("_yes_no")]
    num = [c for c in cols if c.endswith("_1_to_5")]
    key = pd.read_csv(out / f"{test}_KEY.csv")
    jobs = pd.read_csv(out / f"{test}_results.csv")
    sheets = []
    for n in (1, 2, 3):
        s = pd.read_csv(rdir / f"rater{n}_{test}.csv")
        assert set(s["id"]) == set(key["blind_id"]) and len(s) == len(key), f"rater{n}: ids do not match"
        for c in yn:
            s[c] = s[c].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
            assert s[c].notna().all(), f"rater{n}: {c} must be yes or no"
        for c in num:
            s[c] = pd.to_numeric(s[c])
            assert s[c].between(1, 5).all(), f"rater{n}: {c} out of range"
        s["rater"] = n
        sheets.append(s)
    allr = pd.concat(sheets)
    piv = allr.pivot(index="id", columns="rater", values="authentic_1_to_5")
    print("rater agreement (authentic): spearman " + ", ".join(
        f"{a}-{b} {piv[a].rank().corr(piv[b].rank()):.2f}" for a, b in ((1, 2), (1, 3), (2, 3))))
    agg = allr.groupby("id")[num + yn].mean()
    for c in yn:
        agg[c] = (agg[c] >= 0.5).astype(int)
    agg["notes"] = allr.sort_values("rater").groupby("id")["notes"].apply(
        lambda x: " | ".join(f"{i + 1}: {t}" for i, t in enumerate(x.astype(str))))
    agg = agg.reset_index().rename(columns={"id": "blind_id"}).merge(key, on="blind_id").merge(jobs, on="id")
    if kind == "haku":
        agg["haku_core"] = agg["black_sari_yes_no"] * agg["red_border_yes_no"]
    agg.to_csv(out / f"{test}_rated.csv", index=False)
    show = num + (["haku_core"] if kind == "haku" else []) + yn
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    t = agg.groupby(["test", "category", "model_key", "strength", "height"])[show].mean().round(2)
    t.insert(0, "n", agg.groupby(["test", "category", "model_key", "strength", "height"]).size())
    print(t.to_string())
    return agg


if __name__ == "__main__":
    mode, out, test, kind = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    if mode == "build":
        build(out, test, kind)
    else:
        merge(out, test, kind, Path(sys.argv[5]))
