"""Make a blind rating set from a round: shuffled ids, no prompt or model in the file names.

usage: build_blind.py <out_dir> <round>
writes <out_dir>/blind_<round>/bNNN.png, rating_sheet_blank.csv, and <out_dir>/<round>_blind_KEY.csv
"""
import csv
import random
import shutil
import sys
from pathlib import Path

out, rnd = Path(sys.argv[1]), sys.argv[2]
rows = list(csv.DictReader((out / f"{rnd}_results.csv").open(encoding="utf-8")))
blind = out / f"blind_{rnd}"
if blind.exists():
    shutil.rmtree(blind)
blind.mkdir()
random.Random(f"haku-{rnd}").shuffle(rows)
SHEET = ["id", "single_woman_yes_no", "black_sari_yes_no", "red_border_yes_no", "newari_details_yes_no",
         "newari_hair_yes_no", "generic_or_wrong_yes_no", "white_background_yes_no", "authentic_1_to_5",
         "quality_1_to_5", "notes"]
with (out / f"{rnd}_blind_KEY.csv").open("w", newline="", encoding="utf-8") as fk, \
        (blind / "rating_sheet_blank.csv").open("w", newline="", encoding="utf-8") as fs:
    wk, ws = csv.writer(fk), csv.writer(fs)
    wk.writerow(["blind_id", "id"])
    ws.writerow(SHEET)
    for i, r in enumerate(rows, 1):
        bid = f"{rnd}_b{i:03d}"
        shutil.copy(r["path"], blind / f"{bid}.png")
        wk.writerow([bid, r["id"]])
        ws.writerow([bid] + [""] * (len(SHEET) - 1))
print(f"{len(rows)} images in {blind}")
