"""Build a blind rating set from bench outputs: build_blind.py <out_dir> <blind_dir>"""
import csv, random, sys
from pathlib import Path
from PIL import Image

out_dir, blind = Path(sys.argv[1]), Path(sys.argv[2])
blind.mkdir(parents=True, exist_ok=True)
DRESS = {"haku_t1": "Newar dress (Haku Patasi)", "newar": "Newar dress (Haku Patasi)",
         "chaubandi_cholo": "Chaubandi Cholo", "gunyu_cholo": "Gunyu Cholo",
         "tharu": "Tharu traditional dress", "daura_suruwal": "Daura Suruwal", "dhaka_topi": "Dhaka topi (cap)"}
items = []
for cfg in sorted(p for p in out_dir.iterdir() if p.is_dir()):
    for f in sorted(cfg.glob("*.png")):
        prompt, seed = f.stem.rsplit("_s", 1)
        items.append((cfg.name, prompt, int(seed), f))
rng = random.Random(20261213)
rng.shuffle(items)
key_rows, sheet_rows = [], []
for n, (cfg, prompt, seed, f) in enumerate(items, 1):
    bid = f"b{n:03d}"
    Image.open(f).convert("RGB").resize((512, 768), Image.LANCZOS).save(blind / f"{bid}.png")
    key_rows.append([bid, cfg, prompt, seed])
    sheet_rows.append([bid, DRESS[prompt], "", "", "", "", "", ""])
with open(blind.parent / "KEY.csv", "w", newline="") as fh:
    csv.writer(fh).writerows([["id", "config", "prompt", "seed"]] + key_rows)
with open(blind / "rating_sheet_blank.csv", "w", newline="") as fh:
    csv.writer(fh).writerows([["id", "requested_dress", "authentic_1_to_5", "key_parts_correct_yes_no",
                               "looks_generic_yes_no", "subject_correct_yes_no", "quality_1_to_5", "notes"]]
                             + sheet_rows)
ids = [r[0] for r in key_rows]
for r in (1, 2, 3):
    order = ids[:]
    random.Random(r).shuffle(order)
    (blind.parent / f"order_{r}.txt").write_text(", ".join(order))
print(len(items), "images;", sorted({i[0] for i in items}))
