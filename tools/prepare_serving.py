"""Prepare a machine outside Colab to run the Gradio app (Stage 8) with all LoRAs.

usage (from the nepali-dress-lora folder): python tools/prepare_serving.py
Creates ./nepali_dress_lora_work/ (the notebook's project folder outside Colab) with:
  original_lora/      downloaded from Hugging Face at the pinned revision
  released_lora/v1/   v1, copied from results/finetuned_lora/
  released_lora/v2/   v2 and ship.json, copied from results/finetuned_lora_v2/
and checks the SHA-256 of every LoRA file. It never writes to finetuned_lora/ or finetuned_lora_v2/:
these folders are for the LoRAs that you train, and the app uses them first. Then start the app:
  python tools/run_cells.py nepali_dress_lora.py "# v2 helpers" "import gradio as gr"
"""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LORA = "pytorch_lora_weights.safetensors"
ORIGINAL = {"repo": "sushan98/nepal-lora-test", "revision": "466db6dc2a4455bdbfbcfb96051266ddfda25dac",
            "sha256": "130de687553bd49f708038de77c8ed22073a0f50da7ce741853827bd4bb65a76"}
RELEASED = {"v1": "finetuned_lora", "v2": "finetuned_lora_v2"}
TRAINED = ("finetuned_lora", "finetuned_lora_v2")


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


def copy_released(work, root=ROOT):
    """Copy the released LoRAs to released_lora/ and check them. LoRAs that the user trained are not touched."""
    for version, name in RELEASED.items():
        dst = work / "released_lora" / version
        copy_dir(root / "results" / name, dst)
        want = json.loads((dst / "training_config.json").read_text())["weights_sha256"]
        if sha256(dst / LORA) != want:
            raise SystemExit(f"{name}: the weights do not have the SHA-256 of training_config.json.")


def main():
    from huggingface_hub import hf_hub_download
    work = Path("nepali_dress_lora_work").resolve()
    orig = work / "original_lora"
    orig.mkdir(parents=True, exist_ok=True)
    if not (orig / LORA).exists() or sha256(orig / LORA) != ORIGINAL["sha256"]:
        p = hf_hub_download(ORIGINAL["repo"], LORA, revision=ORIGINAL["revision"])
        shutil.copy2(p, orig / LORA)
    if sha256(orig / LORA) != ORIGINAL["sha256"]:
        raise SystemExit("The original LoRA does not have the expected SHA-256.")

    copy_released(work)
    ship = json.loads((work / "released_lora" / "v2" / "ship.json").read_text())
    print(f"Ready in {work}: original, v1 and v2 verified; v2 default = {ship.get('default')}, "
          f"strength {ship.get('strength')}")
    own = [n for n in TRAINED if (work / n / LORA).exists()]
    if own:
        print("The app uses the LoRAs in these folders first:", ", ".join(own))


if __name__ == "__main__":
    main()
