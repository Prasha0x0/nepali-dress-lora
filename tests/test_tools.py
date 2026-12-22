"""Tests of the scripts in tools/ and results/v2/scripts/ (no packages necessary)."""
import csv
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LORA = "pytorch_lora_weights.safetensors"


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_all_scripts_compile():
    for p in ROOT.rglob("*.py"):
        if not any(x.startswith(".") or x == "nepali_dress_lora_work" for x in p.relative_to(ROOT).parts):
            compile(p.read_text(encoding="utf-8"), str(p), "exec")


def test_prepare_serving_keeps_the_trained_loras(tmp_path):
    m = load(ROOT / "tools" / "prepare_serving.py")
    for name in m.TRAINED:
        (tmp_path / name).mkdir()
        (tmp_path / name / LORA).write_bytes(b"my own training")
    m.copy_released(tmp_path)
    for name in m.TRAINED:
        assert (tmp_path / name / LORA).read_bytes() == b"my own training"
    for v in ("v1", "v2"):
        assert (tmp_path / "released_lora" / v / LORA).stat().st_size > 10**6


def test_blind_set_reads_the_results_of_the_evaluation(tmp_path):
    m = load(ROOT / "results" / "v2" / "scripts" / "blind_v2.py")
    evaluation = (ROOT / "results" / "v2" / "scripts" / "colab_eval_v2.py").read_text(encoding="utf-8")
    assert '"nsfw", "path"]' in evaluation and '"path": dst.name' in evaluation
    (tmp_path / "a.png").write_bytes(b"image a")
    (tmp_path / "b.png").write_bytes(b"image b")
    with (tmp_path / "t9_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["id", "category", "path"])
        w.writeheader()
        w.writerow({"id": "a", "category": "newar", "path": "a.png"})
        w.writerow({"id": "b", "category": "newar", "path": str(tmp_path / "b.png")})     # an absolute path works too
    m.build(tmp_path, "t9", "dress")
    key = {r["id"]: r["blind_id"] for r in csv.DictReader((tmp_path / "t9_KEY.csv").open(encoding="utf-8"))}
    assert (tmp_path / "blind_t9" / f"{key['a']}.png").read_bytes() == b"image a"
    assert m.image_path(tmp_path, {"file": "a.png"}) == tmp_path / "a.png"                # older results


def test_haku_review_covers_the_review_words():
    rows = list(csv.DictReader((ROOT / "results/v2/haku_review.csv").open(encoding="utf-8")))
    assert len(rows) == 135 and {r["review"] for r in rows} <= {"wrap", "drape", "man", "group", "other",
                                                                "dance_trousers", "dance_skirt"}
    assert json.loads((ROOT / "results/finetuned_lora_v2/ship.json").read_text())["default"] is True
