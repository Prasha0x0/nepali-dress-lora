"""Prepare a machine outside Colab to run the Gradio app (Stage 8) with all LoRAs.

usage (from the nepali-dress-lora folder): python tools/prepare_serving.py
Creates ./nepali_dress_lora_work/ (the notebook's project folder outside Colab) with:
  original_lora/       downloaded from Hugging Face at the pinned revision
  finetuned_lora/      v1, copied from results/finetuned_lora/
  finetuned_lora_v2/   v2 and ship.json, copied from results/finetuned_lora_v2/
and checks the SHA-256 of every LoRA file. Then start the app:
  python tools/run_cells.py nepali_dress_lora.py "# v2 helpers" "import gradio as gr"
"""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path("nepali_dress_lora_work").resolve()
LORA = "pytorch_lora_weights.safetensors"
ORIGINAL = {"repo": "sushan98/nepal-lora-test", "revision": "466db6dc2a4455bdbfbcfb96051266ddfda25dac",
            "sha256": "130de687553bd49f708038de77c8ed22073a0f50da7ce741853827bd4bb65a76"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def copy_dir(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f, dst / f.name)


def main():
    from huggingface_hub import hf_hub_download
    orig = WORK / "original_lora"
    orig.mkdir(parents=True, exist_ok=True)
    if not (orig / LORA).exists() or sha256(orig / LORA) != ORIGINAL["sha256"]:
        p = hf_hub_download(ORIGINAL["repo"], LORA, revision=ORIGINAL["revision"])
        shutil.copy2(p, orig / LORA)
    assert sha256(orig / LORA) == ORIGINAL["sha256"], "original LoRA hash mismatch"

    copy_dir(ROOT / "results" / "finetuned_lora", WORK / "finetuned_lora")
    copy_dir(ROOT / "results" / "finetuned_lora_v2", WORK / "finetuned_lora_v2")
    for name in ("finetuned_lora", "finetuned_lora_v2"):
        d = WORK / name
        want = json.loads((d / "training_config.json").read_text())["weights_sha256"]
        assert sha256(d / LORA) == want, f"{name}: weights hash mismatch"
    ship = json.loads((WORK / "finetuned_lora_v2" / "ship.json").read_text())
    print(f"Ready in {WORK}: original, v1 and v2 verified; v2 default = {ship.get('default')}, "
          f"strength {ship.get('strength')}")


if __name__ == "__main__":
    main()
