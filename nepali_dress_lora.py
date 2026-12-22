# ---
# jupyter:
#   accelerator: GPU
#   colab:
#     gpuType: T4
#     provenance: []
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Authentic Nepali Dress Generation: continue training an existing Nepal LoRA
#
# **Goal:** generate authentic Nepali traditional dresses (for example Daura Suruwal,
# Haku Patasi, Gunyu Cholo), not generic "Nepali-inspired" images.
#
# **Method:** we do not train a new LoRA from zero. We continue the training of an existing
# Nepal LoRA. The trainable adapter starts from the learned weights of that LoRA (it is not
# only loaded as an inference adapter). We keep a preserved copy of the original LoRA, so
# that we can compare the original and the fine-tuned model.
#
# | Stage | Work | Section |
# | ----- | ---- | ------- |
# | 1 | Download and inspect the existing Nepal LoRA (config, weights, compatibility) | Stage 1 |
# | 2 | Test its generated images (base model vs original LoRA) | Stage 2 |
# | 3 | Collect our Nepali traditional dress images | Stage 3 |
# | 4 | Clean, categorize and caption the dataset | Stage 4 |
# | 5 | Continue LoRA training from the learned weights | Stage 5 |
# | 6 | Evaluate the original vs the fine-tuned model | Stage 6 |
# | 7 | Retrain v2: clean captions, portrait framing, text-encoder adapter | Stage 7 |
# | 8 | Build the Gradio application | Stage 8 |
#
# **Runtime:** Google Colab with a GPU runtime (a T4 is sufficient).
#
# **Quick start (about 6 minutes):** select **Runtime > Run all**. The notebook installs what is
# missing, downloads the image model and starts the app. Open the `gradio.live` link that the app cell
# shows. The app uses FLUX.2 klein 4B. To use Stable Diffusion 1.5 with the trained LoRAs of this
# project, set `APP_ENGINE = "sd15"` in Setup 2. "Run all" stops at the app cell. If you stop the app, the notebook
# stops too: the training never starts by accident. The quick start does not use Google Drive.
#
# **Full pipeline (several hours of GPU time):** in Setup 2, set `RUN_FULL_PIPELINE = True` and
# `USE_DRIVE = True`. All outputs then go to `MyDrive/nepali_dress_lora/`, and you can continue after
# a disconnect. Run the setup
# cells, then one stage at a time (Stages 1 to 7). Each stage reads what it needs from Drive, so you
# can restart the runtime between stages. Then set `APP_ENGINE = "sd15"` and run the app cell again to
# use your own LoRAs.
#
# **Important finding (Stage 1):** the existing Nepal LoRA (`sushan98/nepal-lora-test`) is a
# **Stable Diffusion 1.5** LoRA. The previous version of this notebook loaded **SDXL**. An SD 1.5
# LoRA cannot be loaded into SDXL, and its weights cannot initialize an SDXL adapter. To keep
# the learned weights, this notebook uses the SD 1.5 base model that the LoRA was trained on.

# %% [markdown]
# ## Setup 1: install packages
#
# These are the exact versions that were tested together on a Colab T4 (December 2026: Python 3.13,
# torch 2.14.1). Colab already has most of them, so this cell is fast. It never changes torch. If Colab
# moves to other versions, this cell brings back the tested ones. The same list is in `requirements.txt`.

# %%
# %pip install -q diffusers==0.43.0 transformers==5.24.1 accelerate==1.16.0 peft==0.22.0 safetensors==0.8.0 huggingface_hub==1.33.0 sentencepiece==0.2.3 gradio==6.33.1 imagehash==5.0.3 pillow-heif==1.9.0 bitsandbytes==0.51.0

# %% [markdown]
# ## Setup 2: configuration, storage and shared helpers
#
# Run this cell after every runtime restart. Change the values in the CONFIG block only.

# %%
import os, re, gc, csv, json, math, shutil, random, hashlib, zipfile, datetime, warnings, urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, ImageDraw
from PIL.PngImagePlugin import PngInfo
from IPython.display import display

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================== CONFIG ==============================
# Storage. False (quick start): files go to /content/nepali_dress_lora and are lost when the runtime
# stops. True (full pipeline): files go to Google Drive, MyDrive/nepali_dress_lora, and Colab asks
# for access to your Drive.
USE_DRIVE = False
ALLOW_CPU = False         # True: continue without a GPU (one image then takes several minutes)

# Training. False (quick start): Stages 1 to 7 do not start, also not after you stop the app.
# True: you want to run the full pipeline (several hours of GPU time).
RUN_FULL_PIPELINE = False

# The app. Everyone who has the link can use it. Set a password to ask for a login.
APP_USER, APP_PASSWORD = "friend", ""
SHARE_LINK = True         # True: a public gradio.live link. False: only on this machine

# The image model of the app. "klein": FLUX.2 klein 4B, which draws the dress from a fixed garment description.
# "sd15": Stable Diffusion 1.5 with the LoRAs of this project. A T4 has no space for the two together.
APP_ENGINE = "klein"
KLEIN_LORA = None           # optional LoRA for klein: a folder, or a Hugging Face repo id
KLEIN_LORA_REVISION = None  # the commit hash of that repo (necessary for a repo id)
KLEIN_LORA_SCALE = 1.0      # its default strength in the app
KLEIN_MODEL, KLEIN_STEPS = "black-forest-labs/FLUX.2-klein-4B", 4      # distilled: made for 4 steps, no guidance
KLEIN_REVISION = "e7b7dc27f91deacad38e78976d1f2b499d76a294"

# Existing Nepal LoRA (Stage 1). Pin the revision so that results are reproducible.
LORA_REPO        = "sushan98/nepal-lora-test"
LORA_REVISION    = "466db6dc2a4455bdbfbcfb96051266ddfda25dac"
LORA_WEIGHT_NAME = "pytorch_lora_weights.safetensors"

# Base model. It MUST be the model that the LoRA was trained on (Stage 1 checks this).
BASE_MODEL    = "stable-diffusion-v1-5/stable-diffusion-v1-5"
BASE_REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"

HF_TOKEN    = None        # only for a private repo
SOURCE_LANG = "npi_Deva"  # Gradio input language. Nepali = "npi_Deva", Hindi = "hin_Deva", English only = None

RESOLUTION = 512          # SD 1.5 native resolution, same as the original LoRA training
EVAL_SEEDS = [11, 22, 33] # fixed seeds: every model gets the same starting noise
NEGATIVE_PROMPT = ("blurry, low quality, distorted, deformed, extra limbs, bad hands, "
                   "watermark, text, cartoon, illustration")

# Dress categories. The key is also the dataset folder name.
# "phrase" goes into the captions, the evaluation prompts and the CLIP checks.
# These descriptions are a starting point. Check them with people who know the dresses,
# and add or remove categories to match the images that you collect.
CATEGORIES = {
    "daura_suruwal": {"label": "Daura Suruwal (men)",
        "phrase": "Nepali man wearing traditional daura suruwal, a knee-length double-breasted "
                  "daura tunic tied with strings, fitted suruwal trousers, waistcoat and dhaka topi cap"},
    "gunyu_cholo":   {"label": "Gunyu Cholo (women)",
        "phrase": "Nepali girl wearing traditional gunyu cholo, a tied cholo blouse with a gunyu "
                  "sari wrap and patuka waist sash",      # the words of the v1 and v2 training captions
        "app_phrase": "Nepali woman wearing traditional gunyu cholo, a red velvet cross-over cholo blouse, a "
                      "long red flower-print gunyu wrap skirt, a wide yellow patuka waist sash and "
                      "green and yellow potey bead necklaces"},
    "newar":         {"label": "Newar dress (Haku Patasi)",
        # v2: the words of the v2 captions; the waist cloth is the patuka (tapalan is the men's dress)
        "phrase": "Newar woman wearing haku patasi, a black sari with a red border, white patuka "
                  "waist sash and nyapu shikha, a gold five-strand chain necklace"},
    "dhaka_topi":    {"label": "Dhaka topi (cap)",
        "phrase": "Nepali man wearing a dhaka topi, a traditional Nepali cap made of dhaka fabric "
                  "with a colorful geometric pattern"},
    "chaubandi_cholo": {"label": "Chaubandi Cholo (women)",
        "phrase": "Nepali woman wearing a chaubandi cholo, a traditional cross-over blouse tied "
                  "with strings, worn with a sari"},
    "sari_cholo":    {"label": "Sari with Dhaka cholo (women)",
        "phrase": "Nepali woman wearing a sari with a dhaka fabric cholo blouse and "
                  "a dhaka shawl with geometric pattern"},
    "gurung":        {"label": "Gurung traditional dress",
        "phrase": "Gurung woman wearing traditional Gurung dress, velvet makhamali cholo, "
                  "ghalek cloth tied across the chest, gold jewelry"},
    "sherpa":        {"label": "Sherpa traditional dress",
        "phrase": "Sherpa woman wearing a traditional long chuba robe with a striped "
                  "pangden apron and turquoise jewelry"},
    "tharu":         {"label": "Tharu traditional dress",
        "phrase": "Tharu woman wearing traditional Tharu dress, short cholia blouse, "
                  "wraparound skirt and heavy silver jewelry"},
    "limbu":         {"label": "Limbu traditional dress",
        "phrase": "Limbu woman wearing a traditional mekhli dress with a dhaka shawl "
                  "and gold jewelry"},
}
# Dresses for the next model (v3). The app can use them now, but v1 and v2 have no training photos of them.
# They are not in CATEGORIES, so Stages 2 to 7 still make the same v1 and v2.
NEW_CATEGORIES = {
    "bakkhu": {"label": "Bakkhu (experimental, not trained yet)",
        "phrase": "Nepali woman wearing a bakkhu, a floor-length sleeveless Himalayan wrap robe tied at the "
                  "waist, over a white long-sleeved silk blouse, coral and turquoise bead necklace"},
}
EVAL_TEMPLATE = "a full-body photo of a {phrase}, standing outdoors in Kathmandu, natural light, high detail"
# ====================================================================

# Environment variables for scripts and tests (tools/run_cells.py). In Colab, change the CONFIG block instead.
RUN_FULL_PIPELINE = RUN_FULL_PIPELINE or os.environ.get("NEPALI_FULL_PIPELINE") == "1"
SHARE_LINK = SHARE_LINK and os.environ.get("NEPALI_SHARE") != "0"
APP_PASSWORD = os.environ.get("NEPALI_APP_PASSWORD", APP_PASSWORD)
APP_ENGINE = os.environ.get("NEPALI_APP_ENGINE", APP_ENGINE)
if APP_ENGINE not in ("klein", "sd15"):
    raise ValueError(f'APP_ENGINE must be "klein" or "sd15", not {APP_ENGINE!r}.')

# ---- storage: Google Drive (USE_DRIVE) or /content on Colab, a local folder elsewhere
try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
if os.environ.get("NEPALI_PROJECT_DIR"):
    PROJECT_DIR = Path(os.environ["NEPALI_PROJECT_DIR"]).resolve()
elif IN_COLAB and USE_DRIVE:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").is_dir():   # already mounted: also works in a background job
        drive.mount("/content/drive")
    PROJECT_DIR = Path("/content/drive/MyDrive/nepali_dress_lora")
elif IN_COLAB:
    PROJECT_DIR = Path("/content/nepali_dress_lora")
else:
    PROJECT_DIR = Path("./nepali_dress_lora_work").resolve()

ORIGINAL_DIR  = PROJECT_DIR / "original_lora"        # preserved copy, never written after Stage 1
DATASET_DIR   = PROJECT_DIR / "dataset"
RAW_DIR       = DATASET_DIR / "raw"                  # Stage 3: raw/<category>/*.jpg
UNSORTED_DIR  = RAW_DIR / "_unsorted"                # Stage 3: downloads that still need a category
REJECTED_DIR  = RAW_DIR / "_rejected"                # Stage 3: images that you rejected (not deleted)
PROC_DIR      = DATASET_DIR / "processed"            # Stage 4: cleaned, resized training images
HOLDOUT_DIR   = DATASET_DIR / "holdout"              # Stage 4: real images kept out of training
CAPTIONS_CSV  = DATASET_DIR / "captions.csv"         # Stage 4: edit captions here
SOURCES_CSV   = DATASET_DIR / "sources.csv"          # Stage 3: source and license of each image
ITEM_TAGS_JSON = DATASET_DIR / "item_tags.json"      # Stage 3: dress items labeled in each image (Kaggle set)
CKPT_DIR      = PROJECT_DIR / "checkpoints"          # Stage 5: resumable checkpoints
FINETUNED_DIR = PROJECT_DIR / "finetuned_lora"       # Stage 5: final fine-tuned LoRA
EVAL_DIR      = PROJECT_DIR / "eval"                 # Stages 2 and 6: images and metrics
REPORT_DIR    = PROJECT_DIR / "reports"
for d in (ORIGINAL_DIR, RAW_DIR, UNSORTED_DIR, REJECTED_DIR, PROC_DIR, HOLDOUT_DIR, CKPT_DIR, FINETUNED_DIR, EVAL_DIR, REPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)
STAGE1_JSON = REPORT_DIR / "stage1_inspection.json"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Image generation device and dtype. Training (Stages 5 and 7) needs CUDA. The app and image generation
# also run on a TPU (set NEPALI_DEVICE=xla; needs torch_xla) or, slowly, on a CPU.
IS_XLA = os.environ.get("NEPALI_DEVICE") == "xla"
if IS_XLA:
    import torch_xla.core.xla_model as xm
    DEVICE = xm.xla_device()
GEN_DTYPE = torch.bfloat16 if IS_XLA else torch.float16 if DEVICE == "cuda" else torch.float32
SEED_DEVICE = "cuda" if DEVICE == "cuda" else "cpu"     # XLA has no seeded generator: seed on the CPU
if IS_XLA:
    print("TPU (XLA):", DEVICE, "| generation in bfloat16")
elif DEVICE != "cuda":
    msg = ("No GPU. In Colab, select Runtime > Change runtime type > T4 GPU, then Runtime > Run all again. "
           'If Colab gives you no GPU now, try again later, or set ALLOW_CPU = True and APP_ENGINE = "sd15" (very slow).')
    if IN_COLAB and not ALLOW_CPU:
        raise RuntimeError(msg)
    print("WARNING:", msg)
else:
    print("GPU:", torch.cuda.get_device_name(0))
print("Project folder:", PROJECT_DIR, "(Google Drive)" if USE_DRIVE and IN_COLAB else "")
if IN_COLAB and not USE_DRIVE:
    print("Files are not kept after the runtime stops. For the full pipeline, set USE_DRIVE = True.")

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
try:
    import pillow_heif
    pillow_heif.register_heif_opener()   # phone photos (.heic)
except ImportError:
    pass


# ---- general helpers
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


class StopNotebook(Exception):
    """Stops "Run all" with a short message and no traceback."""
    def _render_traceback_(self):
        return [str(self)]


class ImageStopped(Exception):
    """The visitor left or the app closed, so the image in progress is not necessary."""


def full_pipeline_only(stage):
    """The first line of each stage. "Run all" is the quick start, so it must never start the long stages."""
    if not RUN_FULL_PIPELINE:
        raise StopNotebook(f"{stage} did not start. The quick start is complete and needs no more cells. "
                           f"To run the full pipeline (several hours of GPU time), set RUN_FULL_PIPELINE = True "
                           f"in Setup 2 and run Setup 2 again.")


# ---- released files of this project: one fixed commit, and the hash of each file
RELEASE_URL = "https://raw.githubusercontent.com/Prasha0x0/nepali-dress-lora/14414ab61e074ca64a4655259e804d0779753dda"
RELEASE_SHA256 = {
    "results/finetuned_lora/training_config.json": "dc64487e1436928932ee62bc67db1a63733c07a91c161d877edd5c69b9260b9e",
    "results/finetuned_lora/pytorch_lora_weights.safetensors":
        "0a684bddbcbadaa4613bac8584a1afd467030a04406e60e65256931f7212e029",
    "results/finetuned_lora_v2/training_config.json": "d7f71d5395e9e1b46a25d118eaa7569a44164344d09d3615ff3952bdc3963d40",
    "results/finetuned_lora_v2/ship.json": "cb14dec9891caf0c41f9db1b858cd8e9d7d3ab4b325e2d187cadd02e9d7773e6",
    "results/finetuned_lora_v2/pytorch_lora_weights.safetensors":
        "038f6cc2f2ad834f9d2e1c7a166a9c45824b7a5495d0ef947388ca734e35c33f",
    "results/v2/haku_review.csv": "d3844382c4e715b13944072497354ac93aede5392064ccdd10e340f875cd9cba",
}
RELEASED_V1_DIR, RELEASED_V2_DIR = PROJECT_DIR / "released_lora" / "v1", PROJECT_DIR / "released_lora" / "v2"
RELEASE_V1_FILES = ("training_config.json", "pytorch_lora_weights.safetensors")
RELEASE_V2_FILES = ("training_config.json", "ship.json", "pytorch_lora_weights.safetensors")


def fetch_release_file(path, dest):
    """Download one released file and check its SHA-256. A good local copy is reused."""
    dest = Path(dest)
    if dest.exists() and sha256_file(dest) == RELEASE_SHA256[path]:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.part")
    urllib.request.urlretrieve(f"{RELEASE_URL}/{path}", tmp)
    if sha256_file(tmp) != RELEASE_SHA256[path]:
        tmp.unlink()
        raise RuntimeError(f"The download of {path} does not match its SHA-256. Run this cell again.")
    os.replace(tmp, dest)
    return dest


def lora_complete(folder):
    """A finished LoRA folder: the weights match the hash in training_config.json (which is written last)."""
    cfg, weights = Path(folder) / "training_config.json", Path(folder) / "pytorch_lora_weights.safetensors"
    return (cfg.exists() and weights.exists()
            and sha256_file(weights) == json.loads(cfg.read_text()).get("weights_sha256"))


def first_complete_lora(*folders):
    return next((f for f in folders if lora_complete(f)), None)


def keep_previous_lora(folder):
    """Before a new training result is saved: move the old one to previous/<hash>, so that it is never lost."""
    folder = Path(folder)
    weights = folder / "pytorch_lora_weights.safetensors"
    if weights.exists():
        old = folder / "previous" / sha256_file(weights)[:12]
        old.mkdir(parents=True, exist_ok=True)
        for p in [p for p in folder.iterdir() if p.is_file()]:
            os.replace(p, old / p.name)
        print("The older LoRA is kept in", old)


# ---- training helpers
def freeze(*models):
    for m in models:
        m.requires_grad_(False)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def set_rng_state(state):
    random.setstate(state["python"]); np.random.set_state(state["numpy"]); torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def optimizer_step(scaler, optimizer, params, max_norm=1.0):
    """Clip and step. Returns False if GradScaler skipped the update (fp16 overflow): then the weights did
    not change, so the step counter and the learning rate must not change either."""
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(params, max_norm)
    before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return scaler.get_scale() >= before


def free_gpu(*names):
    """Delete the named global objects and release GPU memory."""
    for n in names:
        if n in globals():
            del globals()[n]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def image_grid(images, cols, labels=None, cell=256):
    rows = math.ceil(len(images) / cols)
    grid = Image.new("RGB", (cols * cell, rows * cell), "white")
    draw = ImageDraw.Draw(grid)
    for i, im in enumerate(images):
        x, y = (i % cols) * cell, (i // cols) * cell
        grid.paste(im.convert("RGB").resize((cell, cell)), (x, y))
        if labels:
            draw.rectangle([x, y, x + cell, y + 16], fill="black")
            draw.text((x + 3, y + 2), str(labels[i])[:40], fill="white")
    return grid


def eval_prompts():
    return {c: EVAL_TEMPLATE.format(phrase=v["phrase"]) for c, v in CATEGORIES.items()}


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def read_csv_safe(path, columns):
    """Read a CSV that this notebook writes. A missing, empty or broken file gives an empty table
    with the expected columns (an earlier run with no images can leave an empty file)."""
    try:
        df = pd.read_csv(path, keep_default_na=False, dtype=str)
    except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame(columns=columns)
    for c in columns:
        if c not in df.columns:
            df[c] = ""
    return df


# ---- LoRA helpers (tested: all 256 learned tensors load exactly and save back unchanged)
def lora_to_peft_keys(state_dict):
    """Diffusers LoRA file keys -> PEFT keys of the UNet ('unet.' prefix removed)."""
    if any(k.startswith(("lora_unet_", "lora_te")) for k in state_dict):
        raise NotImplementedError("Kohya-format LoRA. Convert it to diffusers format first.")
    if any(k.startswith("text_encoder") for k in state_dict):
        raise NotImplementedError("This LoRA also has text-encoder weights. This notebook "
                                  "continues the UNet part only.")
    out = {}
    for k, v in state_dict.items():
        if not k.startswith("unet."):
            continue
        k = k[len("unet."):]
        k = k.replace(".lora.down.weight", ".lora_A.weight").replace(".lora.up.weight", ".lora_B.weight")
        k = k.replace(".lora_down.weight", ".lora_A.weight").replace(".lora_up.weight", ".lora_B.weight")
        out[k] = v
    return out


def load_lora_into_unet(unet, lora_file):
    """Copy learned LoRA weights into the trainable PEFT adapter of `unet`, then verify every tensor.

    Call it AFTER unet.add_adapter(...) and AFTER the LoRA parameters are cast to fp32,
    so that the learned values are not rounded to fp16.
    """
    from safetensors.torch import load_file
    from peft.utils import set_peft_model_state_dict
    peft_sd = lora_to_peft_keys(load_file(str(lora_file)))
    result = set_peft_model_state_dict(unet, peft_sd, adapter_name="default")
    unexpected = getattr(result, "unexpected_keys", None) or []
    if unexpected:
        raise RuntimeError(f"{len(unexpected)} LoRA keys do not fit this UNet, e.g. {unexpected[:3]}")
    params = dict(unet.named_parameters())
    n_ok = 0
    for k, v in peft_sd.items():
        pk = k.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight")
        if pk not in params:
            raise RuntimeError(f"Missing adapter parameter {pk}")
        if not torch.equal(params[pk].detach().float().cpu(), v.float()):
            raise RuntimeError(f"Value mismatch after loading {pk}")
        n_ok += 1
    n_lora = sum(1 for n in params if "lora_" in n)
    if n_ok != n_lora:
        raise RuntimeError(f"Only {n_ok} of {n_lora} adapter tensors were initialized from the file")
    return n_ok


def save_lora(unet, out_dir):
    from peft.utils import get_peft_model_state_dict
    from diffusers import StableDiffusionPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    layers = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionPipeline.save_lora_weights(save_directory=str(out_dir), unet_lora_layers=layers,
                                              safe_serialization=True)


def load_stage1_info():
    if not STAGE1_JSON.exists():
        raise FileNotFoundError("Run Stage 1 first.")
    return json.loads(STAGE1_JSON.read_text())


def verify_original_copy():
    """Check that the preserved original LoRA has not changed since Stage 1."""
    manifest = json.loads((ORIGINAL_DIR / "PRESERVED_COPY.json").read_text())
    for rel, digest in manifest["sha256"].items():
        if sha256_file(ORIGINAL_DIR / rel) != digest:
            raise RuntimeError(f"Preserved original LoRA file changed: {rel}")
    return True


def ensure_original_copy():
    """Download the original LoRA once (pinned revision) with a SHA-256 manifest, or verify that copy."""
    from huggingface_hub import snapshot_download
    manifest_path = ORIGINAL_DIR / "PRESERVED_COPY.json"
    if manifest_path.exists():
        verify_original_copy()
        print("Preserved original copy found and verified (all SHA-256 hashes match).")
        return
    snapshot_download(LORA_REPO, revision=LORA_REVISION, local_dir=str(ORIGINAL_DIR), token=HF_TOKEN)
    files = sorted(p for p in ORIGINAL_DIR.rglob("*")
                   if p.is_file() and ".cache" not in p.parts and p.name != manifest_path.name)
    manifest = {"repo": LORA_REPO, "revision": LORA_REVISION, "downloaded_utc": utc_now(),
                "sha256": {str(p.relative_to(ORIGINAL_DIR)): sha256_file(p) for p in files}}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    for p in files:
        try:
            os.chmod(p, 0o444)      # read-only (Google Drive may ignore this, the hashes still protect it)
        except OSError:
            pass
    print(f"Downloaded and preserved {len(files)} files in {ORIGINAL_DIR}")


# ---- generation helpers
def load_pipeline(adapters=()):
    """SD 1.5 pipeline (fp16 on a GPU, bf16 on a TPU, fp32 on a CPU). adapters: iterable of (name, folder)."""
    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
    # fp16: download the fp16 files only (2.7 GB instead of 5.5 GB)
    fp16 = {"variant": "fp16"} if GEN_DTYPE == torch.float16 else {}
    pipe = StableDiffusionPipeline.from_pretrained(BASE_MODEL, revision=BASE_REVISION, torch_dtype=GEN_DTYPE,
                                                   use_safetensors=True, token=HF_TOKEN, **fp16)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(DEVICE)
    pipe.set_progress_bar_config(disable=True)
    for name, folder in adapters:
        pipe.load_lora_weights(str(folder), weight_name="pytorch_lora_weights.safetensors", adapter_name=name)
    return pipe


def generate_image(pipe, prompt, seed, adapter=None, scale=1.0, steps=25, guidance=7.5,
                   negative_prompt=NEGATIVE_PROMPT, height=RESOLUTION, width=RESOLUTION, extra_adapters=(),
                   on_step=None):
    """adapter=None means the base model without any LoRA. extra_adapters: (name, weight) pairs that are
    active as well, for example the Hyper-SD speed LoRA of the app. on_step(number, latents): called with
    the start noise (0) and after each step; if it returns False, the generation stops.
    Returns (image, nsfw_flag)."""
    listed = pipe.get_list_adapters() if hasattr(pipe, "get_list_adapters") else {}
    names = ([adapter] if adapter is not None else []) + [n for n, _ in extra_adapters]
    weights = ([scale] if adapter is not None else []) + [w for _, w in extra_adapters]
    if not names:
        if listed.get("unet"):
            pipe.disable_lora()
    else:
        pipe.enable_lora()
        pipe.set_adapters(names, adapter_weights=weights)
        te = listed.get("text_encoder", [])
        if te and adapter not in te:
            pipe.text_encoder.disable_adapters()   # a UNet-only LoRA (v1) must not use the v2 text adapter
    g = torch.Generator(SEED_DEVICE).manual_seed(int(seed))
    watch = {}
    if on_step is not None:
        # the same numbers that the pipeline draws from this seed
        noise = torch.randn((1, 4, int(height) // 8, int(width) // 8), device=SEED_DEVICE, dtype=GEN_DTYPE,
                            generator=torch.Generator(SEED_DEVICE).manual_seed(int(seed)))
        if on_step(0, noise) is False:
            raise ImageStopped

        def after_step(p, i, _t, tensors):
            if on_step(i + 1, tensors["latents"]) is False:
                p._interrupt = True
            return {}
        watch = {"callback_on_step_end": after_step, "callback_on_step_end_tensor_inputs": ["latents"]}
    out = pipe(prompt, negative_prompt=negative_prompt, num_inference_steps=int(steps), guidance_scale=float(guidance),
               height=int(height), width=int(width), generator=g, **watch)
    nsfw = bool(out.nsfw_content_detected[0]) if getattr(out, "nsfw_content_detected", None) else False
    return out.images[0], nsfw


# ---- FLUX.2 klein 4B (the "klein" engine of the app)
def check_klein_gpu():
    """klein needs a CUDA GPU with about 15 GB, almost all of it free. Stop with a clear message before the large
    download. The measured peak on a T4 is 13.4 GiB (model, text encoder, safety checker, translator, 640x960)."""
    if DEVICE != "cuda":
        raise StopNotebook('The klein engine needs a GPU. In Colab, select Runtime > Change runtime type > T4 GPU, then '
                           'Runtime > Run all. Without a GPU, set APP_ENGINE = "sd15" and ALLOW_CPU = True in Setup 2 (slow).')
    gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    if gib < 14:
        raise StopNotebook(f'The klein engine needs a GPU with 15 GB. This GPU has {gib:.0f} GB. '
                           f'Set APP_ENGINE = "sd15" in Setup 2, then run Setup 2 and the cells below it again.')
    free_gpu()                                    # memory that torch keeps for later is free too
    free = torch.cuda.mem_get_info(0)[0] / 2**30
    if free < 13.5:
        raise StopNotebook(f"The klein engine needs 13.5 GB of free GPU memory, but only {free:.1f} GB is free. "
                           f"In Colab, select Runtime > Restart session, then Runtime > Run all.")


def check_klein_lora():
    """Find a wrong KLEIN_LORA setting before the 17 GB download. Returns the arguments for load_lora_weights."""
    name, folder = str(KLEIN_LORA), Path(KLEIN_LORA)
    if folder.is_dir():
        files, where = [p.name for p in folder.iterdir()], {}
    elif not re.fullmatch(r"[\w.-]+/[\w.-]+", name) or not KLEIN_LORA_REVISION:
        raise RuntimeError(f"KLEIN_LORA = {name!r} is not a folder on this machine. If it is a Hugging "
                           f"Face repo id, set KLEIN_LORA_REVISION to a commit hash of that repo.")
    elif not re.fullmatch(r"[0-9a-f]{40}", str(KLEIN_LORA_REVISION)):
        raise RuntimeError(f"KLEIN_LORA_REVISION = {KLEIN_LORA_REVISION!r} is not a full commit hash (40 characters).")
    else:
        from huggingface_hub import list_repo_files
        where = {"revision": KLEIN_LORA_REVISION, "token": HF_TOKEN}
        files = list_repo_files(name, **where)
    # diffusers skips files with these words when it looks for the weights
    if not any(f.endswith(".safetensors") and not re.search("scheduler|optimizer|checkpoint", f) for f in files):
        raise RuntimeError(f"KLEIN_LORA = {name!r} has no .safetensors file with the LoRA weights.")
    return where


def load_klein():
    """klein with all parts on the GPU: the transformer in fp16, the Qwen3 text encoder in 4 bits (nf4)."""
    from diffusers import Flux2KleinPipeline
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3ForCausalLM
    lora_source = check_klein_lora() if KLEIN_LORA else {}
    pinned = {"revision": KLEIN_REVISION, "token": HF_TOKEN}
    text_encoder = Qwen3ForCausalLM.from_pretrained(
        KLEIN_MODEL, subfolder="text_encoder", device_map={"": 0}, dtype=torch.float16, **pinned,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.float16))
    # klein reads the outputs of layers 9, 18 and 27 only: remove the unused layers after 28 (0.4 GB, same images)
    text_encoder.model.layers = text_encoder.model.layers[:28]
    text_encoder.config.num_hidden_layers = 28
    tokenizer = AutoTokenizer.from_pretrained(KLEIN_MODEL, subfolder="tokenizer", **pinned)
    pipe = Flux2KleinPipeline.from_pretrained(KLEIN_MODEL, text_encoder=text_encoder, tokenizer=tokenizer,
                                              torch_dtype=torch.float16, device_map="cuda", **pinned)
    pipe.set_progress_bar_config(disable=True)
    if KLEIN_LORA:
        pipe.load_lora_weights(str(KLEIN_LORA), adapter_name="dress", **lora_source)
        if not any(".lora_B." in n and bool(p.any()) for n, p in pipe.transformer.named_parameters()):
            raise RuntimeError(f"The LoRA {KLEIN_LORA} changes nothing in klein. Is it a LoRA for FLUX.2 klein 4B?")
    return pipe


def load_safety_checker():
    """The SD 1.5 safety checker alone (fp16, 0.6 GB). It works on the images of every model."""
    from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
    from transformers import CLIPImageProcessor
    checker = StableDiffusionSafetyChecker.from_pretrained(
        BASE_MODEL, subfolder="safety_checker", revision=BASE_REVISION, variant="fp16", torch_dtype=GEN_DTYPE,
        use_safetensors=True, token=HF_TOKEN).to(DEVICE).eval()
    return checker, CLIPImageProcessor.from_pretrained(BASE_MODEL, subfolder="feature_extractor", revision=BASE_REVISION,
                                                       token=HF_TOKEN)


@torch.no_grad()
def decode_klein(pipe, latents):
    """klein latents (1, 128, height/16, width/16) -> an image, with the decoder of klein (as at the end of its pipeline)."""
    vae = pipe.vae
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(latents)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(latents)
    image = vae.decode(pipe._unpatchify_latents(latents * std + mean).to(vae.dtype), return_dict=False)[0]
    return pipe.image_processor.postprocess(image, output_type="pil")[0]


def generate_klein(pipe, prompt, seed, scale=1.0, height=960, width=640, on_step=None):
    """One image from klein. on_step(number, image): called with the decoded start noise (0) and after each step.
    The last step has no image there (None), because it is the result. If on_step returns False, the generation stops."""
    grid = (int(height) // 16, int(width) // 16)
    noise = torch.randn((1, pipe.transformer.config.in_channels, *grid), device=SEED_DEVICE, dtype=GEN_DTYPE,
                        generator=torch.Generator(SEED_DEVICE).manual_seed(int(seed)))
    if KLEIN_LORA:
        pipe.set_adapters(["dress"], [float(scale)])
    watch = {}
    if on_step is not None:
        if on_step(0, decode_klein(pipe, noise)) is False:
            raise ImageStopped

        def after_step(p, i, _t, tensors):
            # the pipeline keeps the latents as a list of patches, row by row
            image = None if i + 1 == KLEIN_STEPS else decode_klein(p, tensors["latents"].transpose(1, 2).reshape(1, -1, *grid))
            if on_step(i + 1, image) is False:
                p._interrupt = True
            return {}
        watch = {"callback_on_step_end": after_step, "callback_on_step_end_tensor_inputs": ["latents"]}
    return pipe(prompt=prompt, height=int(height), width=int(width), num_inference_steps=KLEIN_STEPS, guidance_scale=1.0,
                latents=noise, **watch).images[0]


def generate_or_reuse(jobs, adapters):
    """Restart-safe generation. jobs: dicts with prompt, seed, adapter, path.
    An image that exists is reused if its record (inside the PNG file) has the same prompt, seed, LoRA
    weights and base model; the other images are generated (the pipeline is loaded only if one is
    needed). Each image is saved at once, so a runtime stop loses at most the image in progress."""
    pipe, results, made = None, [], 0
    lora_sha = {name: sha256_file(Path(folder) / "pytorch_lora_weights.safetensors") for name, folder in adapters}
    for j in jobs:
        p = Path(j["path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        made_from = json.dumps([j["prompt"], NEGATIVE_PROMPT, j["seed"], lora_sha.get(j["adapter"]), BASE_MODEL,
                                BASE_REVISION, RESOLUTION])
        old = Image.open(p) if p.exists() else None
        if old is not None and old.info.get("made_from") == made_from:
            img, nsfw = old.convert("RGB"), old.info.get("nsfw") == "True"
        else:
            if pipe is None:
                pipe = load_pipeline(adapters)
            img, nsfw = generate_image(pipe, j["prompt"], j["seed"], adapter=j["adapter"])
            if old is not None:
                old.close()
            tmp, record = p.with_name(p.stem + ".part.png"), PngInfo()
            record.add_text("made_from", made_from)
            record.add_text("nsfw", str(nsfw))
            img.save(tmp, pnginfo=record)
            os.replace(tmp, p)                       # atomic: the image and its record change together
            made += 1
        results.append((img, nsfw))
    if pipe is not None:
        del pipe
        free_gpu()
    print(f"Images: {len(jobs) - made} reused from Drive, {made} generated.")
    return results


# ---- CLIP judge: automatic proxy metrics (Stage 4 label check, Stages 2 and 6 metrics)
class ClipJudge:
    def __init__(self, name="openai/clip-vit-large-patch14", revision="32bd64288804d66eefd0ccbe215aa642df71cc41"):
        from transformers import CLIPModel, CLIPProcessor
        self.model = CLIPModel.from_pretrained(name, revision=revision, use_safetensors=True,
                                               torch_dtype=torch.float16).to(DEVICE).eval()
        self.proc = CLIPProcessor.from_pretrained(name, revision=revision)

    @staticmethod
    def _features(out):
        # transformers 5 returns an output object, older versions return a tensor
        return out if torch.is_tensor(out) else out.pooler_output

    @torch.no_grad()
    def image_emb(self, images, bs=16):
        embs = []
        for i in range(0, len(images), bs):
            px = self.proc(images=[im.convert("RGB") for im in images[i:i + bs]],
                           return_tensors="pt")["pixel_values"].to(DEVICE, torch.float16)
            embs.append(F.normalize(self._features(self.model.get_image_features(pixel_values=px)).float(), dim=-1))
        return torch.cat(embs)

    @torch.no_grad()
    def text_emb(self, texts):
        t = self.proc(text=list(texts), return_tensors="pt", padding=True, truncation=True, max_length=77).to(DEVICE)
        out = self.model.get_text_features(input_ids=t["input_ids"], attention_mask=t["attention_mask"])
        return F.normalize(self._features(out).float(), dim=-1)

    def category_probs(self, images):
        cats = list(CATEGORIES)
        logits = 100.0 * self.image_emb(images) @ self.text_emb([CATEGORIES[c]["phrase"] for c in cats]).T
        return cats, logits.softmax(dim=-1).cpu()


def clip_metrics(df, judge):
    """Add CLIP proxy metrics to a table of generated images (columns: path, prompt, category)."""
    imgs = [Image.open(p) for p in df["path"]]
    img_e = judge.image_emb(imgs)
    txt_e = judge.text_emb(df["prompt"].tolist())
    df = df.copy()
    df["clip_score"] = (100 * (img_e * txt_e).sum(-1).clamp(min=0)).cpu().numpy()
    cats, probs = judge.category_probs(imgs)
    df["pred_category"] = [cats[i] for i in probs.argmax(-1).tolist()]
    df["category_correct"] = df["pred_category"] == df["category"]
    df["p_true_category"] = [float(probs[i, cats.index(c)]) for i, c in enumerate(df["category"])]
    return df

print("Setup complete.")

# %% [markdown]
# ## Setup 3: shared helpers
#
# Captions, image sizes, negative prompts and dress names for v2 and the app. Run this cell after
# every runtime restart, like Setup 2.

# %%
# v2 helpers (pure functions; tests/test_v2_helpers.py loads this cell alone)
import hashlib
import json
import math as _math
import random
import re
import unicodedata
from pathlib import Path

# Kaggle item labels -> caption words. The name comes first, so that the model learns the name.
ITEM_NAMES = {
    "haku patasi": "haku patasi, a black sari with a red border",
    "tapalan": "tapalan, the long dark Newar men's tunic",
    "haku tapli": "haku tapli, a black Newar cap",
    "nyapu shikha": "nyapu shikha, a gold five-strand chain necklace",
    "gunyo": "gunyu, a sari-like wrap",
    "cholo": "cholo blouse",
    "patuki": "patuki waist sash",
    "tharu head cloth": "a Tharu head cloth",
    "hansuli": "hansuli, a silver neck ring",
    "kanthula": "kanthula, a silver coin necklace",
    "mangiya": "mangiya, a silver head ornament",
    "ali band": "ali band, a silver head band",
    "tharu broad wrist band": "broad silver wrist bands",
    "tharu waist chain": "a silver waist chain",
    "bijaith": "bijaith armlets",
    "chura": "chura bangles",
    "sirbandi": "sirbandi, a forehead band",
    "sirful": "sirful, a flower-shaped head ornament",
    "potey": "potey, a glass bead necklace",
    "naugedi": "naugedi, a gold bead necklace",
    "chyapte sun": "chyapte sun, flat gold earrings",
    "teekma": "teekma",
    "dori": "dori",
    "dhungri": "dhungri",
}
ITEM_ORDER = list(ITEM_NAMES)            # garments first, then jewelry
CULTURE = {"newar": "Newar", "tharu": "Tharu", "gunyu_cholo": "Nepali"}
HAKU_STYLE = {"wrap": "wrapped knee-length", "drape": "worn as a full-length sari"}
DANCE_WORDS = {"dance_trousers": "Newar dance costume with black trousers",
               "dance_skirt": "Newar dance costume with a long flared skirt"}


def person_from_desc(desc):
    """Who is in the image, from the BLIP description: woman, man, girl, boy, couple, group or person."""
    d = " " + str(desc).lower() + " "
    has = lambda pat: re.search(pat, d) is not None
    female, male = has(r"\b(woman|lady|girl|bride)\b"), has(r"\b(man|boy|groom)\b")
    if has(r"\bcouple\b") or (female and male):
        return "couple"
    if has(r"\b(two|three|four|five|several|many|group|people|crowd|women|men|girls|boys|children|family)\b"):
        return "group"
    for p in ("woman", "lady", "girl", "man", "boy"):
        if has(rf"\b{p}\b"):
            return {"lady": "woman"}.get(p, p)
    return "person"


def caption_v2(category, person, items, desc, review, phrase):
    """v2 caption. Kaggle images: who + named items (item name first); others: the category phrase."""
    desc = " ".join(str(desc).split()[:22])
    if not items:
        return f"a photo of a {phrase}, {desc}"
    if review in ("man", "group"):
        person = review
    items = sorted(set(items), key=lambda i: ITEM_ORDER.index(i) if i in ITEM_ORDER else 99)
    if review in DANCE_WORDS or review == "man" or person in ("man", "boy"):
        items = [i for i in items if i != "haku patasi"]
    names = []
    for n, i in enumerate(items):
        name = ITEM_NAMES.get(i, i) if n < 3 else i
        if i == "haku patasi" and review in HAKU_STYLE:
            name += f", {HAKU_STYLE[review]}"
        names.append(name)
    if review in DANCE_WORDS:
        names.insert(0, DANCE_WORDS[review])
    culture = CULTURE.get(category, "Nepali")
    subject = {"couple": f"a {culture} couple", "group": f"a group of {culture} people",
               "person": f"a {culture} person"}.get(person, f"a {culture} {person}")
    return f"a photo of {subject} wearing {', '.join(names)}, {desc}"


BUCKETS = [(512, 512), (512, 640), (640, 512), (512, 768), (768, 512)]


def bucket_for(w, h):
    """The training size group (width, height) nearest to the shape of a w x h image."""
    r = _math.log(w / h)
    return min(BUCKETS, key=lambda b: abs(_math.log(b[0] / b[1]) - r))


WOMENS_DRESSES = {"newar", "gunyu_cholo", "chaubandi_cholo", "sari_cholo", "gurung", "sherpa", "tharu", "limbu"}
MENS_DRESSES = {"daura_suruwal", "dhaka_topi"}
_BASE_NEG = globals().get("NEGATIVE_PROMPT", "blurry, low quality, distorted, deformed, extra limbs, bad hands, "
                                             "watermark, text, cartoon, illustration")
TUNED_NEG = ("portrait, headshot, half body, lehenga, pink, magenta, purple, gold embroidery, face paint, "
             "close-up, cropped head, " + _BASE_NEG)


def negative_for(category):
    """Tuned negative prompt (Haku Patasi test) with gender words that fit the dress, for pictures of adults."""
    if category in WOMENS_DRESSES:
        return "child, teenager, man, male, boy, cap, hat, " + TUNED_NEG
    if category in MENS_DRESSES:
        return "child, teenager, woman, female, " + TUNED_NEG
    return "child, teenager, " + TUNED_NEG


# ---- prompt words: English, Devanagari, romanized Nepali and a mix of them
def _deva(pattern):
    """A Devanagari name as a whole word. A case ending (मा, को, ले ...) may follow; it becomes a separate word."""
    return re.compile(rf"(?<![ऀ-ॿ])(?:{pattern})(?=(?:मा|को|का|की|ले|लाई|सँग|सहित|र)?(?![ऀ-ॿ]))")


def _roman(pattern):
    return re.compile(rf"(?<![a-z])(?:{pattern})(?![a-z])", re.I)


_CHOLO, _CHOLO_NP, _GAP = r"chh?ol[oi]", r"चोल(?:ो|ी|ि)", r"[\s-]*"
_GUNYU, _GUNYU_NP = r"gun(?:iy|ey|y|i|e)(?:oo|ou|u|o)n?", r"गुन(?:्य[ुूो]|िय[ुूो]|ि[उऊ])ँ?"
_CHAU, _CHAU_NP = r"ch(?:au|ou|aw)bandh?(?:i|ee)", r"चौब(?:न्|ं)[दध][िी]"
_NOT_CLOTH = r"(?!\s*(?:quilt|stitch|embroider|work|sari|saree|blanket|throw|scarf|cloth))"     # Bengali kantha
_DHAKA, _DHAKA_NP = r"dhaa?kaa?(?:\s+ko|ko)?", r"ढाका(?:\s*को)?"
# (name in the prompt, romanized spellings, Devanagari spellings). The first match wins, so the longer names come first.
DRESS_NAMES = [(name, _roman(roman), _deva(deva)) for name, roman, deva in [
    ("haku patasi", rf"haa?ku{_GAP}(?:pataa?sh?(?:i|ee)|patsi|parsh?i)", rf"हाक[ुू]{_GAP}(?:प[टत]ास[िी]|पर्स[िी])"),
    ("gunyu cholo", rf"{_GUNYU}{_GAP}{_CHOLO}", rf"{_GUNYU_NP}{_GAP}{_CHOLO_NP}"),
    ("chaubandi cholo", rf"{_CHAU}{_GAP}{_CHOLO}", rf"{_CHAU_NP}{_GAP}{_CHOLO_NP}"),
    ("dhaka cholo", rf"{_DHAKA}{_GAP}{_CHOLO}", rf"{_DHAKA_NP}{_GAP}{_CHOLO_NP}"),
    ("daura suruwal", rf"daa?u?raa?{_GAP}s(?:uru|oor[uo]o?|ur)[wv]aa?l", rf"द(?:ौ|ाउ)रा{_GAP}सुर[ुू्]?वाल"),
    ("dhaka topi", rf"{_DHAKA}{_GAP}top(?:i|ee)", rf"{_DHAKA_NP}{_GAP}टोप[िी]"),
    # angi, tongkok and angdung are forms of the bakkhu
    ("bakkhu", r"ba(?:khkh|kkh|khh|kh|kk)(?:u|oo)|aa?ng(?:i|ee)|tongkok|angdung", r"ब(?:ख्ख|क्ख|ख)[ुू]|आ(?:ङ्|ं)गी"),
    ("gunyu", _GUNYU, _GUNYU_NP),
    ("chaubandi", _CHAU, _CHAU_NP),
    ("nyapu shikha", rf"nh?yaa?pu{_GAP}sh?ikhaa?h?", rf"न्ह?्?याप[ुू]{_GAP}[शस]िख(?:ा|ः|:)?"),
    ("patuka", r"pat(?:u|oo)k(?:aa?|i)", r"पट[ुू]क[ाी]"),
    ("cholo", r"chh?olo", r"चोलो"),
    ("dhaka", r"dhaakaa?", r"ढाका"),
    ("topi", r"topi", r"टोप[िी]"),
    ("tapalan", r"tapaa?lan", r"तपालन"),
    ("pangden", r"pang[\s-]?d(?:h?e|ai)n", r"पा(?:ङ्?|ं)[दड]ेन"),
    ("chuba", r"chh?ub(?:aa?)", r"[चछ][ुू][बप]ा"),
    ("ghalek", r"ghal[ae]?ek", r"घलेक"),
    ("phariya", r"(?:ph|f)ariyaa?", r"फरिया"), ("majetro", r"m[au]jh?etro", r"म[ुू]?जेत्रो"),
    ("shyade", r"sh?yaa?de", r"[शस]्यादे"),
    ("mekhli", r"mekha?l(?:i|ee)", r"मेख्?ल[िी]"),
    ("tharu", r"thaaru", r"थार[ुू]"),
    ("tilhari", r"tila?haa?r(?:i|ee)", r"तिल्?हर[िी]"),
    ("naugedi", r"n[ao]u[\s-]?ged(?:i|ee)", r"नौ\s?गेड[िी]"),
    ("potey", r"pote[y]?|potay", r"पोते"),
    ("sirbandi", r"sh?ir[\s-]?bandh?(?:i|ee)", r"[शस]िर\s?ब(?:न्|ं)द[िी]"),
    ("sirful", r"sh?ir[\s-]?(?:ph|f)(?:u|oo)l", r"[शस]िर\s?फ[ुू]ल"),
    ("tayo", r"taayo|tayo", r"तायो|तायः"),
    ("chyapte sun", r"ch(?:h?ya|e)pte[\s-]*sun", r"च(?:े|्या)प्टे\s*सुन"), ("phuli", r"(?:ph|f)ul(?:i|ee)", r"फुली"),
    ("bulaki", r"bulaa?k(?:i|ee)", r"बुला[ँ]?क[िी]"),
    ("mundri", r"mundar?(?:i|ee)|mundr(?:i|ee)", r"मु(?:न्|ं|ँ)द्र[िी]|मुन्दर[िी]"),
    ("dhungri", r"dhunga?r(?:i|ee)", r"ढु(?:ङ्|ं|ँ)ग्र[िी]"),
    ("chura", r"ch(?:u|oo)raa?", r"चुरा"),
    ("kantha", rf"kanthaa?{_NOT_CLOTH}", r"क(?:ण्|ं|न्)ठा"),
    ("hansuli", r"han?sul(?:i|ee)", r"ह(?:ँ|ं)?सु?ल[िी]"),
    ("jantar", r"jantar(?!\s*mantar)", r"ज(?:न्|ं)तर"),
    ("madwari", r"maa?ndwaa?r(?:i|ee)|madwaa?r(?:i|ee)", r"मा(?:ड|ँड|ण्ड)वार[िी]"),
    ("ghau", r"ghau", r"घौ"),
    ("coral", r"mu(?:n|m)?gaako|mungaa", r"म(?:ु|ू)(?:ँ|ं)?गा"),
    ("turquoise", r"(?:f|ph)iro[jz]aa?", r"फि?ी?रोज़?ा"),
    # places that NLLB often spells wrong
    ("Bhaktapur", r"bhaktapur", r"भक्तपुर"), ("Kathmandu", r"kathmandu", r"काठमा(?:डौ|ण्डौ|न्डौ|ंडौ)[ंँ]?"),
    ("Patan", r"patan", r"पाटन"), ("Lalitpur", r"lalitpur", r"ललितपुर"), ("Kirtipur", r"kirtipur", r"कीर्तिपुर|किर्तिपुर"),
    ("Pokhara", r"pokhara", r"पोखरा"),
]]
# What each ornament looks like, in the words of the v2 captions where the training data has the item
ORNAMENT_WORDS = {n: ITEM_NAMES[n] for n in ("nyapu shikha", "naugedi", "potey", "sirbandi", "sirful", "chura", "hansuli")}
ORNAMENT_WORDS.update({
    "tilhari": "tilhari, a long gold pendant on a green glass bead necklace",
    "tayo": "tayo, a large gold pendant", "bulaki": "bulaki, a gold nose ornament",
    "mundri": "mundri, gold earrings", "dhungri": "dhungri, small gold ear studs",
    "kantha": "kantha, a gold bead necklace", "jantar": "jantar, a square gold amulet necklace",
    "madwari": "madwari, large gold disc earrings", "phuli": "phuli, a small gold nose stud",
    "chyapte sun": ITEM_NAMES["chyapte sun"], "shyade": "shyade, a round wool cap", "ghau": "ghau, a gold amulet box pendant"})
_PEOPLE = ("young woman|older woman|middle-aged woman|grandmother|woman|young man|middle-aged man|man|person|people|"
           "bride|groom|couple")
# These words are also names or English words (Chad, Akash, keta salmon). They count only next to clear Nepali words.
_UNCLEAR = set("chad keta manis kalo seto nilo sanga sundar sundari akash himal naya stri bato ful phul gau ghar nach "
               "khola gham parba bazar nadi sahar rukh purano luga mandir jatra pahad rangin baseko thulo pani".split())
ROMAN_WORDS = {   # romanized Nepali -> English
    **dict.fromkeys(("lagayeko lagaeko lagayeki lagaeki lagayera lagaera laeko laeki layeko layeki lagaune laune "
                     "pahireko pahireki pahirera pahirne").split(), "wearing"),
    **dict.fromkeys("keti ketee yuwati".split(), "young woman"), **dict.fromkeys("keta yuwa".split(), "young man"),
    **dict.fromkeys("mahila aimai stri".split(), "woman"), "purush": "man", "manche": "person", "manchhe": "person",
    "manis": "person", "budhi": "older woman", "budho": "older man", "dulahi": "bride", "dulaha": "groom",
    "sundar": "beautiful", "sundari": "beautiful", "ramro": "beautiful", "ramri": "beautiful",
    "rato": "red", "raato": "red", "kalo": "black", "kaalo": "black", "seto": "white", "hariyo": "green",
    "nilo": "blue", "pahelo": "yellow", "pahenlo": "yellow", "gulabi": "pink", "sunaulo": "golden", "rangin": "colorful",
    "thulo": "large", "purano": "old", "naya": "new", "euta": "a", "eutaa": "a", "euti": "a", "duita": "two",
    "himal": "snowy mountain", "pahad": "hills", "mandir": "temple", "gaun": "village", "gau": "village",
    "ghar": "house", "sahar": "city", "bazar": "market", "bato": "road", "nadi": "river", "khola": "river",
    "jharana": "waterfall", "rukh": "tree", "aakash": "sky", "akash": "sky", "phool": "flower", "phul": "flower",
    "ful": "flower", "jatra": "street festival", "chadparba": "festival", "chad": "festival", "parba": "festival",
    "adhabainse": "middle-aged", "adhbainse": "middle-aged", "hajuraama": "grandmother", "hajurama": "grandmother",
    "sunka": "gold", "jhulungo": "hammock", "chhata": "umbrella", "sirak": "quilt", "sukhauna": "to dry", "dekhiyos": "",
    "bihe": "wedding", "nach": "dance", "gham": "sunlight", "ujyalo": "bright light", "bihana": "morning",
    "sanjh": "evening", "saanjh": "evening", "gahana": "jewelry", "gahanaa": "jewelry", "sunko": "gold",
    "chandiko": "silver", "ubhieko": "standing", "ubhiyeko": "standing", "ubhieki": "standing", "ubhiyeki": "standing",
    "baseko": "sitting", "baseki": "sitting", "hasdai": "smiling", "hasdei": "smiling", "hansdai": "smiling",
    "haseko": "smiling", "nachdai": "dancing", "nachdei": "dancing", "nacheko": "dancing", "hinddai": "walking",
    "herdai": "looking", "bokeko": "carrying", "bokeki": "carrying", "sanga": "with", "sangai": "with",
    "lugaa": "clothes", "luga": "clothes", "poshak": "dress", "pahiran": "dress"}
_PLACE_WORDS = {"agadi": "in front of", "agaadi": "in front of", "pachhadi": "behind", "pachadi": "behind",
                "najik": "near", "mathi": "on", "bhitra": "inside", "bahira": "outside", "chheuma": "beside",
                "bichma": "in the middle of"}
_PLACES = "Bhaktapur|Kathmandu|Patan|Lalitpur|Kirtipur|Pokhara"
_SMALL_WORDS = {"ra": "and", "ko": "", "ka": "", "ki": "", "le": "", "lai": "", "pani": "", "ani": "and", "hos": ""}


def canonical_names(text, found=None):
    """One spelling for each dress and ornament name, for all scripts. found: a list that gets the names."""
    text = unicodedata.normalize("NFC", str(text)).replace("\u200c", "").replace("\u200d", "")
    text = re.sub(r"\s*[।॥]", ",", text)                 # the Nepali full stop is no part of a word
    for name, roman, deva in DRESS_NAMES:
        def put(m, name=name):
            if found is not None and name not in found:
                found.append(name)
            return m.group() if " ".join(m.group().lower().split()) == name.lower() else name
        text = roman.sub(put, text)
        text = re.sub(r"(?<=[a-z])(?=[ऀ-ॿ])", " ", deva.sub(put, text))
    return text


def protect_dress_names(text):
    return canonical_names(text)


def romanized_to_english(text):
    """Word by word, with the place words and "wearing" moved to the English order. The CLIP text encoder
    of SD 1.5 needs the words, not the grammar. A text with no known romanized Nepali word is not changed."""
    text = re.sub(rf"\b({_ROMAN_COLOURS})\s+rang\s*ko\b", r"\1", text, flags=re.I)        # "of red colour" -> "red"
    text = re.sub(rf"(?<!in )\b({_PLACES})\s*maa?\b", r"in \1", text, flags=re.I)
    words = re.findall(r"[A-Za-z]+", text)
    stem = lambda w: w[:-2] if w[-2:] in ("ma", "ko") and w[:-2] in ROMAN_WORDS else w
    known = [stem(w.lower()) for w in words if stem(w.lower()) in ROMAN_WORDS]
    hits = len(known)
    if all(w in _UNCLEAR for w in known) and (hits < 2 or 2 * hits < len(words)):
        # "nilo" can be a name, but directly before a garment it is a colour: "nilo bakkhu"
        return re.sub(rf"\b({_ROMAN_COLOURS})(?=(?:\s+(?:{_CLOTH_WORDS}))*\s+(?:{_GARMENT_WORDS})\b)",
                      lambda m: ROMAN_WORDS[m[1].lower()], text, flags=re.I)
    nepali = hits >= 2 or hits / len(words) >= 0.2       # enough to read "ma", "ko", "ra" as Nepali too
    text = re.sub(r"\bpani (?=bok|bhar|li(?:era|yera|eki|yeki))", "water ", text, flags=re.I)   # pani: water, or "also"
    place = "|".join(_PLACE_WORDS)
    if nepali:
        text = re.sub(rf"\b([A-Za-z]+?)(?:\s*ko)?\s+({place})\b", lambda m: f", {_PLACE_WORDS[m[2].lower()]} {m[1]}",
                      text, flags=re.I)
        text = re.sub(r"\b([A-Za-z]+)\s+maa?\b", r", in \1", text, flags=re.I)

    def one(m):
        w = m.group().lower()
        if w in ROMAN_WORDS:
            return ROMAN_WORDS[w]
        if stem(w) != w:
            return (", in " if w.endswith("ma") else "") + ROMAN_WORDS[stem(w)]
        return _SMALL_WORDS.get(w, m.group()) if nepali else m.group()
    text = re.sub(r"[A-Za-z]+", one, text)
    out = []
    for part in (re.sub(r"\s+", " ", p).strip() for p in text.split(",")):
        who = rf"((?:a |two )?(?:beautiful )?(?:{_PEOPLE}))"
        part = re.sub(rf"^(?!{who})(.+?) wearing {who}\b", r"\3 wearing \2", part)     # X lagayeki keti
        part = re.sub(rf"^{who} (?!wearing)(.+?) wearing\b", r"\1 wearing \2", part)   # keti X lagayeki
        if part:
            out.append(part)
    return ", ".join(out)


# Small words and verb endings of romanized Nepali. One of them alone can be English, and with a capital a name ("Le Mans").
_NEPALI_GRAMMAR = re.compile(r"\b(?:(?i:[a-z]+(?:dai|dei|eki|eko|ideu|ichhin|inchhin))|chha|chhan|chhin|chaiyo|hos|ra|ma|ko|ki|lai|le|bata|"
                             r"sanga|jasto|pani|hai|euta|euti|mero|meri)\b")


def looks_nepali(text):
    """Devanagari, a known romanized word, or two different words of Nepali grammar."""
    return (bool(re.search(r"[ऀ-ॿ]", text)) or romanized_to_english(text) != text
            or len({w.lower() for w in _NEPALI_GRAMMAR.findall(text)}) > 1)


def prompt_to_english(text, translate):
    """Any mix of English, Devanagari and romanized Nepali -> an English prompt. translate: a function that
    translates Devanagari text (None: Devanagari text stays as it is). With the attribute "word_list", it reads
    romanized Nepali and mixed text too, and gets the whole prompt. Dress names never go missing."""
    found = []
    text = canonical_names(text, found)
    if hasattr(translate, "word_list"):
        words = [line.partition(" = ")[0] for line in translate.word_list(text)]       # "Nilo" or "Seto" can be a name
        text = translate(text) if looks_nepali(text) or any(w[0].islower() and w not in _UNCLEAR for w in words) else text
    else:
        text = romanized_to_english(text)
    if translate and re.search(r"[ऀ-ॿ]", text):
        text = re.sub(r"लगाए(?=(?:की|को|का)(?![ऀ-ॿ]))", "पहिरे", text)     # NLLB reads लगाएकी (wears) as "planted"
        rest = text
        for n in found:
            rest = re.sub(re.escape(n), " ", rest, flags=re.I)
        n_np, n_en = len(re.findall(r"[ऀ-ॿ]+", rest)), len(re.findall(r"[A-Za-z]+", rest))
        if n_np >= n_en:
            text = translate(text)                      # a Nepali sentence: translate it as a whole
        else:                                           # an English sentence with some Nepali words
            text = re.sub(r"[ऀ-ॿ]+(?:\s+[ऀ-ॿ]+)*", lambda m: re.sub(r"^(the|a|an) ", "", translate(m.group()).strip(" ."), flags=re.I), text)
    missing = [n for n in found if n.lower() not in text.lower() and not any(n != o and n in o for o in found)]
    return re.sub(r"\s+", " ", text + "".join(f", {n}" for n in missing)).strip(" ,")


def describe_ornaments(text, dress=""):
    """Add a short description after the first use of each ornament name ("potey" -> "potey, a glass bead necklace").
    dress: the dress description before the prompt. Its ornaments need no second description (CLIP reads 77 tokens)."""
    for name, words in ORNAMENT_WORDS.items():
        if words not in text.lower() and name not in dress:
            extra = words[len(name):]
            text = re.sub(rf"\b{name}\b{_NOT_CLOTH}(?!\s*mantar)(?:\s+(?:{extra.split()[-1]}))?", lambda m: m.group()[:len(name)] + extra, text,
                          count=1, flags=re.I)
    return text


# Names of garments in an English prompt -> dress category. The full outfits come first.
DRESS_KEYWORDS = [
    ("newar", r"haku\s*pat[a]?si|haku\s*parsi"),
    ("daura_suruwal", r"daura|suruwal|labeda"),
    ("gunyu_cholo", r"\bgunyu\b"),
    ("bakkhu", r"\bbakkhu\b"),
    ("limbu", r"mekhli"),
    ("sherpa", r"\bchuba\b|pangden"),
    ("sari_cholo", r"dhaka\s+cholo|dhaka\s+blouse|sari\s+with\s+(a\s+)?dhaka"),
    ("chaubandi_cholo", r"chaubandi"),
    ("dhaka_topi", r"dhaka\s+topi|dhaka\s+cap|\btopi\b(?!\s+antelope)"),
    ("gurung", r"ghalek|makhamali"),
]
# These can also be a part of another outfit: a Daura Suruwal with a Dhaka topi, a gunyu with a chaubandi cholo.
_CAN_BE_A_PART = {"sherpa", "gurung", "sari_cholo", "chaubandi_cholo", "dhaka_topi"}
# Names of peoples. They count only when the prompt names no garment. "Jyapu" alone is a farmer, not a dress.
PEOPLE_KEYWORDS = [
    ("newar", r"\b(?:jyapu(?:ni)?|newari?)\s+(?:traditional\s+)?(?:dress|attire|costume|outfit|sari)\b"),
    ("gurung", r"gurung"),
    ("sherpa", r"sherpa(?!([\s-]*(lined|fleece|jacket|hoodie|blanket|collar)))"),
    ("tharu", r"\btharu\b"),
    ("limbu", r"limbu"),
]
# Words between two garment names that show a second person
_OTHER_WEARER = re.compile(
    r"\b(?:wom[ae]n|m[ae]n|girls?|boys?|lady|ladies|person|people|friends?|husband|wife|mother|father|grandmother|grandfather|"
    r"daughter|son|sister|brother|bride|groom|couple|child|children|another|others?|beside|next to|one in)\b")


def dress_categories(text, klein=False):
    """All different dresses that a prompt names (any spelling), the most complete outfit first.
    klein=True: a chuba is a bakkhu, because the two have the same garment description."""
    t = canonical_names(text or "").lower()
    found = [(cat, m) for cat, pat in DRESS_KEYWORDS if (m := re.search(pat, t))]
    kept = []
    for cat, m in found:
        if klein and cat == "sherpa" and "chuba" in t:
            cat = "bakkhu"
        if cat in _CAN_BE_A_PART and any(_same_outfit(t, cat, m, other, o) for other, o in kept):
            continue
        if cat not in [k for k, _ in kept]:
            kept.append((cat, m))
    return [cat for cat, _ in kept] or [cat for cat, pat in PEOPLE_KEYWORDS if re.search(pat, t)]


def _same_outfit(text, part, part_match, outfit, outfit_match):
    """Is this garment a part of the outfit, and not the dress of a second person?"""
    first, second = sorted((part_match, outfit_match), key=lambda m: m.start())
    between = text[first.end():second.start()]
    if part == "chaubandi_cholo" and outfit == "gunyu_cholo" and "with" not in between:
        # "gunyu and chaubandi cholo" is one outfit; "gunyu cholo and chaubandi cholo" are two dresses
        if re.match(r" cholo", text[outfit_match.end():]):
            return False
    return not _OTHER_WEARER.search(between)


def detect_category(text):
    """The dress category named in a prompt (any spelling), or None (used when no category is chosen)."""
    return next(iter(dress_categories(text)), None)


# ---- the garment descriptions for klein, which does not know the dress names (app, APP_ENGINE = "klein")
# This is the only place in the notebook with these texts: the look "final" of training/details.json, the best look
# of each dress in the blind tests on the development prompts.
GARMENT_TEXT = {
    "haku_patasi": (
        "The dress is Newar haku patasi: a black hand-woven cotton sari wrapped around the hips with straight front "
        "pleats, with one broad red border at the lower edge. The sari is short: the red border crosses both shins "
        "halfway between the knee and the ankle, and both bare ankles and feet are fully visible below it. She wears "
        "a fitted dark blouse with a small red woven pattern and long sleeves, a white cotton patuka sash wound twice "
        "around the waist, and a white shawl with a red edge from one shoulder to the opposite hip. Red glass bead "
        "necklaces and gold earrings, hair in a bun with a flower."),
    "gunyu_cholo": (
        "The dress is Nepali gunyu cholo: a fitted red velvet chaubandi cholo blouse with long sleeves and a closed "
        "round neck. One velvet front panel overlaps the other: its diagonal edge runs from the neck across the chest "
        "to the side of the ribs, where two narrow cloth ties are knotted just above the sash. A wide bright yellow "
        "patuka sash is wound flat several times around the waist. Below it a wrapped bright red skirt printed with "
        "large multicoloured flowers falls to the ankles. Around her neck she wears long necklaces of green and "
        "yellow glass pote beads with a small gold cylinder, the tilhari. She has a gold sirbandi on the forehead and "
        "large round gold earrings."),
    "bakkhu": (
        "The dress is Himalayan bakkhu: a sleeveless floor-length wrap robe of dark silk brocade, crossed in front "
        "and tied at the waist, over a cream silk blouse with long sleeves and a crossed collar, a pangden apron with "
        "narrow horizontal rainbow stripes in front, and a necklace of coral, turquoise and dzi beads with a gold "
        "ghau box."),
}
# dress category -> garment description. The other dresses (also Chaubandi Cholo) use their own "phrase".
GARMENT_OF = {"newar": "haku_patasi", "gunyu_cholo": "gunyu_cholo", "bakkhu": "bakkhu"}
# A colour that the user gives to a garment. (the words in the prompt, the parts in the description)
_MAIN_PARTS = {"haku_patasi": ("sari",), "gunyu_cholo": ("skirt", "blouse"), "bakkhu": ("robe",)}
_PART_WORDS = [(r"gunyu cholo|dress|clothes|outfit|costume", None),            # None: the main parts of the dress
               (r"chaubandi cholo|chaubandi|cholo|choli|blouse", ("blouse",)), (r"gunyu|phariya|skirt", ("skirt",)),
               (r"haku patasi|sari|saree", ("sari",)), (r"bakkhu|chuba|robe|gown", ("robe",)),
               (r"patuka|sash", ("sash",)), (r"shawl", ("shawl",)), (r"border|hem", ("border",)), (r"apron|pangden", ("apron",))]
_SHADE = "dark|light|deep|bright|pale|royal|sky"
_COLOUR = (rf"(?:(?:{_SHADE}) )?(?:red|maroon|crimson|pink|magenta|purple|violet|blue|navy|turquoise|teal|green|yellow|"
           rf"mustard|orange|golden|gold|silver|brown|cream|white|black|gr[ea]y)")
_CLOTH_WORDS = ("silk|velvet|cotton|wool|woollen|brocade|woven|printed|patterned|floral|traditional|nepali|newari?|himalayan|"
                "beautiful|long|new|old|colou?r|colou?red")
_GARMENT_WORDS = "|".join(w for w, _ in _PART_WORDS) + "|daura suruwal|dhaka topi|dhaka cholo|topi|ghalek|majetro|mekhli|tapalan"
_ROMAN_COLOURS = "rato|raato|kalo|kaalo|seto|hariyo|nilo|pahelo|pahenlo|gulabi|sunaulo"


def garment_colours(prompt, garment):
    """{part of the garment description: colour} for each colour that stands directly before a garment word.
    The colour of one part ("a white blouse") wins over the colour of the whole dress ("a blue gunyu cholo")."""
    whole, single = {}, {}
    for words, parts in _PART_WORDS:
        for m in re.finditer(rf"\b({_COLOUR}(?:(?: and |, | )(?:{_COLOUR}))?)(?![\w-])(?: (?:{_CLOTH_WORDS}))* (?:{words})\b",
                             prompt, re.I):
            if words.startswith("gunyu|") and re.match(r" cholo", prompt[m.end():], re.I):
                continue                                         # "gunyu cholo" is the whole dress
            for part in parts or _MAIN_PARTS[garment]:
                (single if parts else whole).setdefault(part, " ".join(m[1].lower().split()))
    return {**whole, **single}


def recolour(text, part, colour):
    """Give `colour` to each mention of the word `part` that has a colour. A clause is the text between two commas or
    full stops. The colour before the word counts; for the first mention, also the colour after it ("robe of dark silk").
    A colour that the text already has stays as it is ("red" for "bright red", but not "dark red" for "red")."""
    clauses, first, done = re.split(r"([,.;:])", text), None, False
    wanted = re.findall(rf"\b{_COLOUR}\b", colour)
    known = all(re.search(rf"\b{w}\b", text) for w in wanted)
    for n, c in enumerate(clauses):
        at = re.search(rf"\b{part}\b", c)
        if not at:
            continue
        old = list(re.finditer(rf"\b(?:{_COLOUR}|dark)\b", c))
        old = [m for m in old if m.end() <= at.start()][-1:] or [m for m in old if m.start() > at.start() and first is None][:1]
        first = n if first is None else first
        if old:
            done = True
            now = old[0].group()
            if now != colour and not (known and re.sub(rf"^(?:{_SHADE}) ", "", now) in wanted):   # else: the tested text
                clauses[n] = c[:old[0].start()] + colour + c[old[0].end():]
    if first is not None and not done:
        clauses[first] = re.sub(rf"\b{part}\b", f"{colour} {part}", clauses[first], count=1)
    return "".join(clauses)


def klein_category(text):
    """detect_category, but a chuba is a bakkhu also when the prompt says Sherpa."""
    return next(iter(dress_categories(text, klein=True)), None)


def klein_prompt(prompt_en, category, phrase=""):
    """The user's words, then the garment description. A garment colour from the user goes into the description."""
    garment = GARMENT_OF.get(category)
    text = GARMENT_TEXT[garment] if garment else f"A {phrase}." if phrase else ""
    if garment:
        for part, colour in garment_colours(prompt_en, garment).items():
            text = recolour(text, part, colour)
    prompt_en = prompt_en.strip()
    return f"{prompt_en}{'' if prompt_en.endswith(('.', '!', '?')) else '.'} {text}" if text else prompt_en


def is_flagged(category, predicted, p_predicted, limit=0.6):
    """Stage 4: CLIP is sure that an image shows another dress category."""
    return predicted != category and float(p_predicted) > limit


# ---- training runs (Stages 5 and 7): one folder for each run, and a sample order that can continue
def training_files(metadata):
    """A metadata.jsonl file and all images that it names: the data part of the fingerprint."""
    metadata = Path(metadata)
    if not metadata.exists():
        raise RuntimeError(f"{metadata} is missing. Run Stage 3 (collect), Stage 4 (clean and caption) and, for v2, "
                           f"Stage 7a first.")
    rows = [json.loads(line) for line in metadata.read_text(encoding="utf-8").splitlines()]
    return [metadata] + [metadata.parent / r["file_name"] for r in rows]


def run_fingerprint(data_files, parents, settings):
    """A hash of the training data (names and bytes), the start weights and the settings."""
    h = hashlib.sha256()
    for p in sorted(Path(p) for p in data_files):
        h.update(p.name.encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    h.update(json.dumps([sorted(parents), settings], sort_keys=True, default=str).encode())
    return h.hexdigest()


def open_run(root, fingerprint, settings, force=False):
    """The checkpoint folder of a training run. It continues the newest run with the same fingerprint, else it
    starts a new folder. force=True never continues a finished run or a run that was not forced."""
    root = Path(root)
    runs = []
    for f in root.glob("run_*/run.json"):
        info_ = json.loads(f.read_text())
        if info_["fingerprint"] == fingerprint and (not force or (info_["forced"] and not info_["finished"])):
            runs.append((info_["number"], f.parent))
    if runs:
        return max(runs)[1]
    number = 1 + max([int(p.name.split("_")[1]) for p in root.glob("run_*_*")], default=0)
    folder = root / f"run_{number:03d}_{fingerprint[:8]}"
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps({"number": number, "fingerprint": fingerprint, "forced": bool(force),
                                                 "finished": False, "settings": settings}, indent=2, default=str))
    return folder


def finish_run(folder):
    f = Path(folder) / "run.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), "finished": True}, indent=2))


def last_checkpoint(folder, files=("state.pt", "pytorch_lora_weights.safetensors")):
    """The newest complete step_N folder, or None."""
    ok = [c for c in Path(folder).glob("step_*") if all((c / f).exists() for f in files)]
    return max(ok, key=lambda c: int(c.name.split("_")[1]), default=None)


class ResumableSampler:
    """Endless sample order, fixed by the seed: epoch k is always the same list. `drawn` is the position,
    so a resumed run continues with the next image and does not start the order again."""
    def __init__(self, n, seed, weights=None, drawn=0):
        self.n, self.seed, self.weights, self.drawn = n, seed, weights, drawn

    def _epoch(self, k):
        r = random.Random(f"{self.seed}-{k}")
        return r.choices(range(self.n), self.weights, k=self.n) if self.weights else r.sample(range(self.n), self.n)

    def __iter__(self):
        while True:
            k, pos = divmod(self.drawn, self.n)
            for i in self._epoch(k)[pos:]:
                self.drawn += 1
                yield i


# %% [markdown]
# ## Quick start: the app without training
#
# **Runtime > Run all** runs this cell and the app cell below it. With `APP_ENGINE = "klein"` (default),
# this cell only checks the GPU. The app cell downloads the model.
#
# With `APP_ENGINE = "sd15"`, this cell downloads the original Nepal LoRA (Hugging Face) and the released
# v1 and v2 LoRAs of this project (GitHub, one fixed commit), and checks their SHA-256 against the values
# in this notebook. The files go to `released_lora/`, not to the folders of the training stages, so they
# never replace a LoRA that you trained and the training never looks finished. To train everything
# yourself, skip this cell and the app cell, set `RUN_FULL_PIPELINE = True`, and run Stages 1 to 7 first.

# %%
# Quick start: check the GPU (klein), or download the released LoRAs of this project (sd15)
if APP_ENGINE == "klein":
    check_klein_gpu()
    print("The klein engine does not use the SD 1.5 LoRAs: no LoRA download.")
else:
    ensure_original_copy()
    for folder, src, names in ((RELEASED_V1_DIR, "results/finetuned_lora", RELEASE_V1_FILES),
                               (RELEASED_V2_DIR, "results/finetuned_lora_v2", RELEASE_V2_FILES)):
        for name in names:
            fetch_release_file(f"{src}/{name}", folder / name)
        print(f"Released LoRA ready (SHA-256 verified): {folder}")
print("Quick start ready. Now run the next cell (the app).")

# %% [markdown]
# ---
# ## Stage 8: Gradio application (the app)
#
# This cell starts the app and keeps running. Open the `gradio.live` link that it shows (or use the
# app below the cell). To stop the app, stop this cell. The notebook then stops too: it does not go on
# to the training.
#
# `APP_ENGINE` in Setup 2 selects the image model:
#
# | | `"klein"` (default) | `"sd15"` |
# | --- | --- | --- |
# | Model | FLUX.2 klein 4B, 4 steps | Stable Diffusion 1.5 with the LoRAs of this project |
# | How it knows the dress | a fixed description of each garment | training on photos |
# | Time for one image on a T4 | about 8 to 9 s (640x960), 6 s (512x768) | about 2.5 s (Fast), 7 to 8.5 s (Standard) (512x768) |
# | First download | 17 GB, then the translator (5 GB) | 2.7 GB, then the translator (5 GB) |
#
# The translator loads in the background, so English prompts work first. A prompt with Nepali words needs
# some seconds more than an English prompt, because the translator goes to the GPU before the image starts.
#
# **What to expect from klein:** it does not know the names Haku Patasi, Gunyu Cholo and Bakkhu. The app
# adds a description of the garment to your prompt, and klein draws that description. The result is not
# perfect: small parts of a dress can be wrong. The other dresses have only a short description, and we
# did not test them with klein. AI makes the people in the images. They are not real people.
#
# - **Prompt:** English, Nepali (Devanagari), romanized Nepali, or a mix. A small version of Gemma 4 E4B
#   with a list of 2,400 everyday Nepali words translates the prompt, because the image models understand
#   only English well. A glossary knows the dress and ornament names in many spellings and never loses
#   them. The app shows the full English prompt. Read it: the translator can still make mistakes. Without
#   a GPU, NLLB-200 translates only Devanagari, with more mistakes.
# - **From noise to image:** the app shows the image while it forms. After that, a slider goes
#   through every step, from pure noise to the final image.
# - **Dress (optional):** adds the description of that dress to the prompt. With no choice, the app
#   looks for a dress name in the prompt. If the prompt names two dresses, the app asks you to choose
#   one in this list. If you name a colour for the garment ("a blue bakkhu"), the
#   app puts your colour into the description (klein).
# - **More settings:** size and seed, and the LoRA strength if you set `KLEIN_LORA` (klein).
# - **Only with `"sd15"`:** the negative prompt, guidance and steps, the model (base, original Nepal LoRA,
#   v1, v2) and **Compare models**. **Fast** mode (default) adds the Hyper-SD 8-step LoRA: 8 steps,
#   guidance 5. **Standard** mode is the tested v2 setting: 30 steps, guidance 9.
# - **Safety:** the safety checker of SD 1.5 checks each image and each step in the slider, with both models.
# - **Who can use it:** everyone who has the link. To ask for a password, set `APP_PASSWORD` in Setup 2.
#   One image is made at a time; other people wait in a short queue.

# %%
import gradio as gr
import io
import logging
import queue
import threading
import time
import traceback
# Import the translator classes here, in the main thread: imports inside a background thread can
# deadlock with the imports of the image model load (Python 3.13 _DeadlockError).
from transformers import AutoTokenizer, Gemma4ForCausalLM, M2M100ForConditionalGeneration
from diffusers import AutoencoderTiny, DDIMScheduler
from huggingface_hub import hf_hub_download, snapshot_download


def release_app(error=None):
    """Close the app of the last run of this cell, if there is one, and free the GPU. The lock: wait for an image or a
    translator load in progress. error: its traceback keeps the variables of each function alive, also a loaded model."""
    if "APP_CLOSED" not in globals():
        return
    APP_CLOSED.set()
    while error is not None:
        traceback.clear_frames(error.__traceback__)
        error = error.__cause__ or error.__context__
    if "demo" in globals():
        demo.close()
    with GPU_LOCK:
        free_gpu("demo", "app_pipe", "tiny_vae", "translator", "nllb", "SCHEDULERS", "safety_checker")   # nllb: older versions


release_app()                                         # a second run of this cell
KLEIN = APP_ENGINE == "klein"
if KLEIN:
    check_klein_gpu()
logging.getLogger("diffusers.pipelines.stable_diffusion.safety_checker").setLevel(logging.ERROR)   # the app tells it
APP_CLOSED = threading.Event()                        # set when this cell stops
GPU_LOCK = threading.Lock()                           # one pipeline: one image at a time, on every route

# The translator for a GPU: Gemma 4 E4B with a vocabulary for Nepali and English only, in 4 bits (training/make_translator.py).
# Without a GPU it is too slow, and NLLB-200 600M translates the Devanagari words on the CPU. The main branch of NLLB has
# only pytorch_model.bin, so this is Hugging Face's pinned safetensors conversion (PR 45, by SFconvertbot).
TRANSLATOR_REPO, TRANSLATOR_REVISION = (
    ("HFprasha/nepali-prompt-translator", "f116a7b10c8f4e51f79c34676ac3356b918abab7") if DEVICE == "cuda"
    else ("facebook/nllb-200-distilled-600M", "a3e77be725cf30383f1faeb8d2f0b0ea98ac554e"))
translator_ready, translator_error = threading.Event(), []


class StaysOnCpu(torch.nn.Module):
    """A table of token vectors that .to("cuda") does not move: the list hides it from torch."""
    def __init__(self, table):
        super().__init__()
        self.table = [table]

    def forward(self, ids):
        return self.table[0](ids.cpu()).to(ids.device)


class GemmaTranslator:
    """A prompt in Nepali, romanized Nepali or a mix -> an English prompt. The model waits in normal memory and goes to the
    GPU for one translation, because klein needs the GPU memory for the image. Its largest table never goes there."""
    CASE =r"(?:maa?|ko|ka|ki|le|lai|sanga|bata)?"
    VERB = (r"(?:d*[ae]i|y?ek[oai]|y?era|ne|nu|na|nus|nuhos|ira[hk]*e(?:k[oai])?|irakh?e(?:k[oai])?|i|ch+a|ch+e|ch+an|ch+in|in|os|eu)")

    def __init__(self, folder, lock, closed):
        self.lock, self.closed = lock, closed
        read = lambda name: json.loads((Path(folder) / name).read_text(encoding="utf-8"))
        self.tok = AutoTokenizer.from_pretrained(folder)
        self.ids = read("token_ids.json")                       # the original id of each row in the small vocabulary
        self.rows = {t: i for i, t in enumerate(self.ids)}
        self.pieces = {p: i for i, p in enumerate(self.tok.convert_ids_to_tokens(self.ids))}
        prompt = read("prompt.json")                            # the rules, two examples and a word list
        self.messages = prompt["messages"]
        self.words = [([(f, re.compile(self.pattern(f), re.I)) for f in w["ne"] + w["roman"]], w["en"]) for w in prompt["words"]]
        self.model = Gemma4ForCausalLM.from_pretrained(folder, dtype=torch.float16, device_map={"": "cpu"}).eval()
        self.model.model.embed_tokens_per_layer = StaysOnCpu(self.model.model.embed_tokens_per_layer)

    def pattern(self, form):
        """Devanagari: the start of a word. Latin letters: a word with a case ending, or a verb stem ("tip*") with a verb ending."""
        if re.search(r"[ऀ-ॿ]", form):
            return rf"(?<![ऀ-ॿ]){re.escape(form)}"
        return rf"(?<![A-Za-z]){re.escape(form.rstrip('*'))}{self.VERB if form.endswith('*') else self.CASE}(?![A-Za-z])"

    def encode(self, text):
        """The rows for a text. A token that the small vocabulary does not have is written with shorter ones."""
        out = []
        for t in self.tok(text, add_special_tokens=False)["input_ids"]:
            if t in self.rows:
                out.append(self.rows[t])
                continue
            piece = self.tok.convert_ids_to_tokens(t)
            while piece:
                n = next((n for n in range(len(piece), 0, -1) if piece[:n] in self.pieces), 0)
                # a character that has no piece of its own is written with its bytes
                names = [piece[:n]] if n else [f"<0x{b:02X}>" for b in piece[0].encode()]
                out += [self.pieces[name] for name in names if name in self.pieces]
                piece = piece[max(n, 1):]
        return out

    def word_list(self, text):
        """The entries of the word list that are in the text. A longer match hides the shorter ones in it."""
        found, used, out = [], [], []
        for forms, en in self.words:
            for form, pattern in forms:
                found += [(m.end() - m.start(), -m.start(), m.end(), m.group(), en) for m in pattern.finditer(text)]
        for _, start, end, form, en in sorted(found, reverse=True):
            if not any(-start < b and a < end for a, b, _ in used):
                used.append((-start, end, f"{form} = {en}"))
        for _, _, line in sorted(used):
            if line not in out:
                out.append(line)
        return out

    def __call__(self, text):
        words = self.word_list(text)
        ask = {"role": "user", "content": text + ("\n\nWord list: " + "; ".join(words) if words else "")}
        rows = self.encode(self.tok.apply_chat_template(self.messages + [ask], add_generation_prompt=True, tokenize=False))
        with self.lock, torch.no_grad():
            if self.closed.is_set():
                raise gr.Error("The app is stopped.")
            try:
                self.model.to("cuda")
                x = torch.tensor([rows], device="cuda")
                y = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=400, do_sample=False)
            finally:
                self.model.to("cpu")
                torch.cuda.empty_cache()
        # The answer has two lines: the prompt in clean Devanagari, which helps the model to understand it, and in English.
        answer = self.tok.decode([self.ids[i] for i in y[0, len(rows):].tolist()], skip_special_tokens=True)
        out = answer.partition("English:")[2].strip().strip('"')
        meaning = lambda m: next((line.partition(" = ")[2] for line in self.word_list(m.group())), "")
        out = re.sub(r"[ऀ-ॣ०-ॿ]+", meaning, re.sub(r"[।॥]", ".", out))      # a word that the model left in Devanagari
        out = re.sub(r"\s+", " ", out).strip()
        if not re.search(r"[A-Za-z]{2}", out):
            raise gr.Error("The translator found no English words for this prompt. Please write it in a different way.")
        return out


class NllbTranslator:
    """Devanagari -> English, on the CPU."""

    def __init__(self, folder, lock, closed):
        self.lock, self.closed = lock, closed
        self.tok = AutoTokenizer.from_pretrained(folder, src_lang=SOURCE_LANG)
        self.model = M2M100ForConditionalGeneration.from_pretrained(folder, use_safetensors=True, dtype=torch.float32).eval()

    def __call__(self, text):
        with self.lock, torch.no_grad():
            if self.closed.is_set():
                raise gr.Error("The app is stopped.")
            y = self.model.generate(**self.tok(text, return_tensors="pt", truncation=True), max_length=200,
                                    forced_bos_token_id=self.tok.convert_tokens_to_ids("eng_Latn"))
        return self.tok.batch_decode(y, skip_special_tokens=True)[0]


def load_translator(name, revision, make, closed, lock, ready, error):
    """Load the translator in the background, so the app starts while it downloads (5 GB, without a GPU 2.5 GB).
    The arguments belong to one run of this cell: a thread that is still downloading must not change a newer app."""
    global translator
    try:
        folder = snapshot_download(name, revision=revision, allow_patterns=["*.json", "*.jinja", "*.safetensors"])
        with lock:               # from_pretrained changes the default dtype of torch: make no image at the same time
            if not closed.is_set():
                translator = make(folder, lock, closed)
    except Exception as e:
        error.append(f"{type(e).__name__}: {e}")      # the text only: a traceback keeps a half loaded model in memory
    finally:
        ready.set()


def no_translator(text):
    """Stands in while there is no translator. Romanized Nepali still works, word by word."""
    if not translator_error:             # do not wait here: other people wait for the same queue
        raise gr.Error("The Nepali translator is still loading. Try again in a minute, or write in English.")
    print("The Nepali translator did not load:", translator_error[0])
    raise gr.Error("The Nepali translator did not load. Please write in English or romanized Nepali.")


def prompt_translator():
    if not SOURCE_LANG:
        return None
    return translator if translator_ready.is_set() and "translator" in globals() else no_translator


tiny_vae = None
try:
    if KLEIN:
        app_pipe = load_klein()
        safety_checker, safety_features = load_safety_checker()
        MODES, DEFAULT_MODE = {"4 steps": ("klein", KLEIN_STEPS, 1.0)}, "4 steps"
        MODEL_CHOICES = {"FLUX.2 klein 4B" + (" with the LoRA" if KLEIN_LORA else ""): None}
        DEFAULT_MODEL, DEFAULT_STRENGTH = list(MODEL_CHOICES)[0], float(KLEIN_LORA_SCALE)
        SIZES = {"Portrait 640x960": (640, 960), "Portrait 512x768 (faster)": (512, 768), "Square 768x768": (768, 768)}
    else:
        # Your own trained LoRAs come first. Without them, the app uses the released LoRAs (Quick start).
        V1_DIR = first_complete_lora(FINETUNED_DIR, RELEASED_V1_DIR)
        V2_APP_DIR = first_complete_lora(PROJECT_DIR / "finetuned_lora_v2", RELEASED_V2_DIR)
        v2_ship = (json.loads((V2_APP_DIR / "ship.json").read_text())
                   if V2_APP_DIR and (V2_APP_DIR / "ship.json").exists() else {})
        app_adapters = [("original", ORIGINAL_DIR)]
        if V1_DIR:
            app_adapters.append(("finetuned", V1_DIR))
        if V2_APP_DIR:
            app_adapters.append(("finetuned_v2", V2_APP_DIR))
        app_pipe = load_pipeline(adapters=app_adapters)

        # Fast mode: the Hyper-SD 8-step LoRA (ByteDance) makes an image in 8 steps instead of 30 (about 3 times
        # faster). In the blind test of 13 December 2026 it also scored higher (results/benchmarks_2026-12-13/).
        HYPER_REPO, HYPER_FILE = "ByteDance/Hyper-SD", "Hyper-SD15-8steps-CFG-lora.safetensors"
        HYPER_REVISION = "bc08d970a87c74c71209491d64e3525845698863"
        app_pipe.load_lora_weights(hf_hub_download(HYPER_REPO, HYPER_FILE, revision=HYPER_REVISION),
                                   adapter_name="hyper8")
        SCHEDULERS = {"standard": app_pipe.scheduler,
                      "fast": DDIMScheduler.from_config(app_pipe.scheduler.config, timestep_spacing="trailing")}
        MODES = {"Fast (8 steps)": ("fast", 8, 5.0), "Standard (30 steps)": ("standard", 30, 9.0)}  # kind, steps, guidance
        DEFAULT_MODE = "Fast (8 steps)"

        # A tiny image decoder (TAESD, 5 MB) for the steps in the slider. Without it, the slider shows rough previews.
        try:
            tiny_vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=GEN_DTYPE,
                                                       revision="614f76814bbe30edbe2e627ace1c2234c81a2c0e").to(DEVICE).eval()
        except Exception as e:
            print("The slider shows rough previews, because TAESD did not load:", e)
        # the pipeline has its own safety checker; the app also uses it for the previews
        safety_checker = getattr(app_pipe, "safety_checker", None)
        safety_features = getattr(app_pipe, "feature_extractor", None)

        MODEL_CHOICES = {"Base SD 1.5 (no LoRA)": None, "Original Nepal LoRA": "original"}
        if V1_DIR:
            MODEL_CHOICES["Fine-tuned v1 (ours)"] = "finetuned"
        if V2_APP_DIR:
            MODEL_CHOICES["Fine-tuned v2 (ours)"] = "finetuned_v2"
        DEFAULT_MODEL = ("Fine-tuned v2 (ours)" if v2_ship.get("default", True) and "Fine-tuned v2 (ours)" in MODEL_CHOICES
                         else "Fine-tuned v1 (ours)" if "Fine-tuned v1 (ours)" in MODEL_CHOICES else list(MODEL_CHOICES)[-1])
        DEFAULT_STRENGTH = float(v2_ship.get("strength", 1.0)) if DEFAULT_MODEL == "Fine-tuned v2 (ours)" else 1.0
        SIZES = {"Portrait 512x768": (512, 768), "Square 512x512": (512, 512)}

    # Start the translator load only now, after the model loads above: their imports must not run at the
    # same time as the imports of the background thread. Without the translator, English prompts still work.
    if SOURCE_LANG:
        threading.Thread(target=load_translator, daemon=True, args=(
            TRANSLATOR_REPO, TRANSLATOR_REVISION, GemmaTranslator if DEVICE == "cuda" else NllbTranslator,
            APP_CLOSED, GPU_LOCK, translator_ready, translator_error)).start()
except BaseException as e:           # a failed download, or a stop of this cell: do not keep half an app on the GPU
    release_app(e)
    raise

APP_CATEGORIES = {**CATEGORIES, **NEW_CATEGORIES}
if KLEIN:
    APP_CATEGORIES["bakkhu"] = {**APP_CATEGORIES["bakkhu"], "label": "Bakkhu or chuba (women)"}
ANY_DRESS = "Find it in my prompt"
CATEGORY_CHOICES = [ANY_DRESS] + [v["label"] for v in APP_CATEGORIES.values()]
LABEL_TO_CAT = {v["label"]: k for k, v in APP_CATEGORIES.items()}
MAX_PROMPT_CHARS, MAX_STEPS = 600, 50
MAX_PROMPT_TOKENS = 512 if KLEIN else 77              # the text encoder does not read more
print("Models:", MODEL_CHOICES, "| default:", DEFAULT_MODEL, "strength", DEFAULT_STRENGTH)


def negative_for_label(category_label):
    return negative_for(LABEL_TO_CAT.get(category_label))


def prompt_tokens(text):
    """The length of a prompt for the text encoder, counted as the pipeline counts it."""
    if KLEIN:
        text = app_pipe.tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                      add_generation_prompt=True, enable_thinking=False)
    return len(app_pipe.tokenizer(text).input_ids)


def fit_prompt(words, whole):
    """The longest start of the user's words with which the whole prompt fits into the text encoder. The pipeline cuts
    a longer prompt without a message: klein then loses the dress description, SD 1.5 the last words of the user."""
    if prompt_tokens(whole(words)) <= MAX_PROMPT_TOKENS:
        return words
    low, high = 0, len(words) - 1
    while low < high:
        middle = (low + high + 1) // 2
        low, high = (middle, high) if prompt_tokens(whole(words[:middle])) <= MAX_PROMPT_TOKENS else (low, middle - 1)
    return (words[:low].rpartition(" ")[0] or words[:low]).rstrip(" ,;:")


def build_prompt(user_prompt, category_label, negative):
    """Returns (English prompt, negative prompt, note for the status line). With no category chosen, a dress named in
    the prompt selects the category; its negative prompt is used if the box was not edited.
    klein has no negative prompt, and its dress description comes after the user's words."""
    prompt_en = prompt_to_english((user_prompt or "").strip()[:MAX_PROMPT_CHARS], prompt_translator())
    if not re.search(r"\w", prompt_en):           # nothing was written, or nothing is left after the translation
        raise gr.Error("Please describe the image first.")
    cat, note = LABEL_TO_CAT.get(category_label), ""
    found = [] if cat else dress_categories(prompt_en, klein=KLEIN)
    if len(found) > 1:                            # the description of one dress must not go to the other one
        raise gr.Error("Your prompt names more than one dress. Please choose one in the Dress list: "
                       + " or ".join(APP_CATEGORIES[c]["label"] for c in found) + ".")
    if found:
        cat = found[0]
        note = f"Dress found in your prompt: {APP_CATEGORIES[cat]['label']}. "
    info = APP_CATEGORIES[cat] if cat else {"phrase": ""}
    if KLEIN:
        dress = GARMENT_TEXT.get(GARMENT_OF.get(cat), info["phrase"])
        whole = lambda words: klein_prompt(words, cat, info["phrase"])
    else:
        dress = info.get("app_phrase", info["phrase"])
        whole = lambda words: f"a photo of an adult {dress}, {words}" if dress else words     # without "adult": some look young
    prompt_en = describe_ornaments(prompt_en, dress)
    short = fit_prompt(prompt_en, whole)
    if short != prompt_en:
        note += "Your prompt was too long, so its last words were left out. "
    prompt_en = whole(short)
    if KLEIN:
        return prompt_en, "", note
    negative = (negative or "")[:MAX_PROMPT_CHARS]
    if found and negative.strip() == negative_for(None).strip():
        negative = negative_for(cat)
    return prompt_en, negative, note


def pick_seed(seed):
    seed = -1 if seed is None else int(seed)       # an empty seed box means random
    return int(torch.randint(0, 2**31, (1,)).item()) if seed < 0 else seed % 2**32


def mode_defaults(mode):
    _, steps, guidance = MODES[mode]
    return steps, guidance


def use_mode(mode):
    """Set the scheduler of the mode. Returns the extra adapters: the Hyper-SD LoRA in Fast mode."""
    kind = MODES.get(mode, MODES[DEFAULT_MODE])[0]
    app_pipe.scheduler = SCHEDULERS[kind]
    return [("hyper8", 1.0)] if kind == "fast" else []


# ---- the image while it forms
# SD 1.5 works on 4 x 96 x 64 numbers ("latents"). This matrix turns them into rough colors, at almost no cost.
LATENT_TO_RGB = torch.tensor([[0.298, 0.207, 0.208], [0.187, 0.286, 0.173], [-0.158, 0.189, 0.264],
                              [-0.184, -0.271, -0.473]])


def rough_preview(latents, scale=4):
    if isinstance(latents, Image.Image):          # klein: generate_klein already decoded this step
        return latents
    x = latents[0].float().cpu().permute(1, 2, 0) @ LATENT_TO_RGB
    im = Image.fromarray(((x / 2 + 0.5).clamp(0, 1) * 255).byte().numpy())
    return im.resize((im.width * scale, im.height * scale), Image.BICUBIC)


@torch.no_grad()
def is_unsafe(im):
    """The safety checker of SD 1.5 on one image."""
    px = safety_features(im, return_tensors="pt").pixel_values.to(DEVICE, GEN_DTYPE)
    return bool(safety_checker(images=np.zeros((1, 8, 8, 3)), clip_input=px)[1][0])


def safe_preview(latents):
    """The preview, or None if the safety checker does not accept it."""
    im = rough_preview(latents)
    return None if safety_checker is not None and is_unsafe(im) else im


def to_bytes(im, kind="JPEG", **kw):
    buf = io.BytesIO()
    im.save(buf, format=kind, **kw)
    return buf.getvalue()


@torch.no_grad()
def step_frames(latents, final):
    """The images for the slider (JPEG bytes): noise, each step, and the final image, and the number of hidden steps.
    The safety checker sees each picture that the slider shows. A blocked step shows the step before it."""
    frames, hidden = [], 0
    with GPU_LOCK:                               # the app must not remove the decoder while it works
        if APP_CLOSED.is_set():
            raise gr.Error("The app is stopped.")
        if tiny_vae is not None:
            for i in range(0, len(latents) - 1, 8):
                x = tiny_vae.decode(torch.cat(latents[:-1][i:i + 8]).to(DEVICE, GEN_DTYPE)).sample
                x = ((x.float() / 2 + 0.5).clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
                frames += [Image.fromarray(a) for a in x]
        frames = frames or [rough_preview(x, scale=8) for x in latents[:-1]]
        for n in range(1, len(frames)):          # step 0 is pure noise
            if safety_checker is not None and is_unsafe(frames[n]):
                frames[n], hidden = frames[n - 1], hidden + 1
    return [to_bytes(f, quality=80) for f in frames] + [to_bytes(final, "PNG")], hidden


def locked_generate(mode, on_step=None, stopped=lambda: False, **job):
    """The only way to the shared pipeline. The lock is held by the thread that uses the GPU, so a visitor who
    closes the page can never leave it locked. The scheduler and the adapters change inside the lock.
    stopped(): True if nobody waits for this image any more."""
    with GPU_LOCK:
        if APP_CLOSED.is_set():
            raise gr.Error("The app is stopped.")
        if stopped():
            raise ImageStopped
        if KLEIN:
            img = generate_klein(app_pipe, on_step=on_step, **{k: job[k] for k in ("prompt", "seed", "scale", "height", "width")})
            return img, is_unsafe(img)
        return generate_image(app_pipe, extra_adapters=use_mode(mode), on_step=on_step, **job)


def generate_steps(mode, **job):
    """Generator: ("wait",) each second before the start, ("step", number, latents) while the image forms, then
    ("done", image, nsfw, all latents). klein gives decoded images in the place of the latents, and None for its last step."""
    events, stop, closed, latents = queue.Queue(), threading.Event(), APP_CLOSED, []
    stopped = lambda: stop.is_set() or closed.is_set()

    def on_step(i, x):
        latents.append(x.detach().clone() if torch.is_tensor(x) else x)      # klein: images
        events.put(("step", i, latents[-1]))
        return not stopped()                               # False: stop this image

    def work():
        try:
            events.put(("done", *locked_generate(mode, on_step=on_step, stopped=stopped, **job), latents))
        except BaseException as e:
            events.put(("error", e))

    threading.Thread(target=work, daemon=True).start()
    try:
        while True:
            try:
                event = events.get(timeout=None if latents else 1)
            except queue.Empty:          # Gradio can close this generator only when it yields: a visitor can leave now
                yield ("wait",)
                continue
            while event[0] == "step" and not events.empty():     # a slow connection: show the newest step only
                event = events.get()
            if event[0] == "error":
                raise event[1]
            yield event
            if event[0] == "done":
                return
    finally:
        stop.set()


def app_generate(user_prompt, category_label, model_label, strength, steps, guidance, seed, negative, size,
                 mode=DEFAULT_MODE):
    steps, closed = KLEIN_STEPS if KLEIN else min(max(int(steps), 1), MAX_STEPS), APP_CLOSED
    nepali = SOURCE_LANG and looks_nepali(canonical_names(user_prompt or "", []))
    yield {out_status: "Translating your prompt into English." if nepali else "Reading your prompt.",
           step_in: gr.update(interactive=False), out_frames: []}
    if closed.is_set():                           # a request of a stopped app must not use the models of the next run
        return
    message = None
    try:
        (prompt_en, negative, note), seed = build_prompt(user_prompt, category_label, negative), pick_seed(seed)
    except gr.Error as e:
        message = e.message                       # the text only: the traceback keeps the translator in memory
    if message:
        yield {out_status: message}               # the message stays after the error box closes
        raise gr.Error(message)
    w, h = SIZES[size]
    wait = SOURCE_LANG and not translator_ready.is_set() and GPU_LOCK.locked()      # for a few seconds
    status = note + ("The Nepali translator is loading. Your image starts after that." if wait else "Starting from noise.")
    yield {out_status: status, out_prompt: prompt_en, out_seed: seed}
    if closed.is_set():
        return
    checked = 0.0
    for event in generate_steps(mode, prompt=prompt_en, seed=seed, adapter=MODEL_CHOICES[model_label],
                                scale=float(strength), steps=steps, guidance=guidance, negative_prompt=negative,
                                height=h, width=w):
        if event[0] == "wait":
            yield {out_status: status}
        elif event[0] == "step":
            preview = None
            if event[2] is None:                         # the last step of klein: the result comes next
                pass
            elif event[1] == 0:                          # pure noise: no check necessary
                preview = rough_preview(event[2])
            elif time.time() - checked > 0.4:            # the check shares the GPU with the image: not at every step
                checked, preview = time.time(), safe_preview(event[2])
            yield {out_status: f"Forming the image. Step {event[1]} of {steps}.",
                   step_in: gr.update(maximum=steps, value=event[1]), **({out_img: preview} if preview else {})}
    _, img, nsfw, latents = event
    if nsfw:
        gr.Warning("The safety checker blocked this image. Try another seed.")
        yield {out_img: None, out_status: "The safety checker blocked this image. Try another seed."}
        return
    ready = f"Image ready. {note}Move the slider to go back to the noise."
    yield {out_img: img, out_status: ready}
    frames, hidden = step_frames(latents, img)
    last = len(frames) - 1
    yield {out_frames: frames, step_in: gr.update(maximum=last, value=last, interactive=True),
           out_status: ready + (" The safety checker hid some of the steps." if hidden else "")}


def show_step(frames, step):
    if not frames:
        return gr.skip()
    return Image.open(io.BytesIO(frames[min(max(int(step), 0), len(frames) - 1)]))


def app_compare(user_prompt, category_label, model_label, strength, steps, guidance, seed, negative, size,
                mode=DEFAULT_MODE):
    steps, gallery, closed, message = min(max(int(steps), 1), MAX_STEPS), [], APP_CLOSED, None
    yield {out_status: "Reading your prompt.", out_gallery: gr.update(value=[], visible=True)}
    if closed.is_set():
        return
    try:
        (prompt_en, negative, note), seed = build_prompt(user_prompt, category_label, negative), pick_seed(seed)
    except gr.Error as e:
        message = e.message
    if message:
        yield {out_status: message}
        raise gr.Error(message)
    w, h = SIZES[size]
    yield {out_prompt: prompt_en, out_seed: seed}
    for n, (label, adapter) in enumerate(MODEL_CHOICES.items(), 1):
        yield {out_status: f"Making image {n} of {len(MODEL_CHOICES)}: {label}."}
        if closed.is_set():
            return
        img, nsfw = locked_generate(mode, prompt=prompt_en, seed=seed, adapter=adapter, scale=float(strength),
                                    steps=steps, guidance=guidance, negative_prompt=negative, height=h, width=w)
        gallery.append((img, label + (" (blocked by the safety checker)" if nsfw else "")))
        yield {out_gallery: gallery}
    yield {out_status: f"Comparison ready. {note}All images have the same prompt and seed."}


# ---- look: black cotton, a red border and a small woven pattern
APP_FONT = ["system-ui", "Nirmala UI", "Kohinoor Devanagari", "Noto Sans Devanagari", "Mangal", "sans-serif"]
APP_THEME = gr.themes.Base(primary_hue="rose", secondary_hue="stone", neutral_hue="stone", font=APP_FONT,
                           font_mono=["ui-monospace", "Consolas", *APP_FONT]).set(
    body_background_fill="#f7f5f0", body_background_fill_dark="#191817",
    block_background_fill="#fffdf8", block_background_fill_dark="#232120",
    body_text_color="#24211f", body_text_color_dark="#f7f2e9",
    body_text_color_subdued="#59534e", body_text_color_subdued_dark="#c9c1b7",
    block_title_text_color="*body_text_color", block_title_text_color_dark="*body_text_color",
    block_label_text_color="*body_text_color", block_label_text_color_dark="*body_text_color",
    input_background_fill="#ffffff", input_background_fill_dark="#1c1b1a",
    input_border_color="#817970", input_border_color_dark="#91877d",
    input_placeholder_color="#6b645d", input_placeholder_color_dark="#b3aaa0",
    slider_color="#81283a", slider_color_dark="#efa5ad",
    checkbox_background_color_selected="#81283a", checkbox_background_color_selected_dark="#b8485c",
    checkbox_border_color_selected="#81283a", checkbox_border_color_selected_dark="#efa5ad",
    button_primary_background_fill="#81283a", button_primary_background_fill_hover="#692031",
    button_primary_text_color="#ffffff", button_primary_background_fill_dark="#efa5ad",
    button_primary_background_fill_hover_dark="#fac0c5", button_primary_text_color_dark="#2b1519",
    button_primary_text_color_hover_dark="#2b1519")
APP_CSS = """
#nd-app { max-width: 72rem; margin-inline: auto; gap: 1.1rem; line-height: 1.55; }
#nd-header { position: relative; overflow: hidden; padding: 1.5rem clamp(1rem, 3vw, 2rem) 1.1rem;
  background: var(--block-background-fill); border: 1px solid var(--border-color-primary); border-radius: .8rem; }
#nd-header::before { content: ""; position: absolute; inset: 0 0 auto; height: 8px; background:
  conic-gradient(from 135deg at 50% 0%, #f5d99c 90deg, transparent 0) top / 16px 4px repeat-x,
  conic-gradient(from 315deg at 50% 100%, #f5d99c 90deg, transparent 0) bottom / 16px 4px repeat-x, #81283a; }
#nd-header h1 { font-size: 1.5rem; margin: 0 0 .3rem; }
#nd-layout { align-items: flex-start; gap: clamp(1rem, 3vw, 2rem); }
#nd-stage { width: min(100%, 512px); margin-inline: auto; }
#nd-stage img { width: 100%; height: auto; }
#nd-generate, #nd-compare { min-height: 44px; }
#nd-caption, #nd-status { width: min(100%, 512px); margin-inline: auto; }
#nd-caption p { color: var(--body-text-color-subdued); font-size: .92rem; }
#nd-status { min-height: 1.6em; }
#nd-status p { font-weight: 600; }
#nd-app :focus-visible { outline: 3px solid var(--body-text-color) !important; outline-offset: 2px; }
@media (max-width: 720px) { #nd-layout { flex-direction: column; align-items: stretch; } }
@media (prefers-reduced-motion: reduce) {
  #nd-app *, #nd-app *::before, #nd-app *::after { animation-duration: .01ms !important; transition-duration: 0s !important; } }
"""
EXAMPLES = ["A young woman in Haku Patasi, white background",
            "हाकु पटासी लगाएकी महिला, पुरानो मन्दिर अगाडि",
            "haku patasi lagayeki mahila, mandir ko agadi",
            "A smiling woman in हाकु पटासी at a jatra in Patan"]
APP_INTRO = ("Describe a picture in English, नेपाली or romanized Nepali. Haku Patasi works. "
             "Gunyu Cholo and Chaubandi Cholo still come out wrong. We are working on them.")
if KLEIN:
    EXAMPLES = ["A young woman in Haku Patasi in a brick courtyard in Bhaktapur, morning light",
                "गुन्यु चोलो लगाएकी महिला नदी किनारमा उभिएकी, बिहानको घाम",
                "nilo bakkhu lagayeki hajuraama, himal ko agadi",
                "A smiling woman in हाकु पटासी at a jatra in Patan"]
    APP_INTRO = ("Describe a picture in English, नेपाली or romanized Nepali. The app draws Haku Patasi, Gunyu Cholo and "
                 "Bakkhu from a written description of each dress. It is not perfect: small parts of a dress can be wrong. "
                 "AI makes the people in the images. They are not real people.")
# On a phone the picture is below the buttons: bring it into view
SHOW_RESULT = """() => { if (innerWidth <= 720) document.querySelector("#nd-result").scrollIntoView({behavior: "smooth"}); }"""

with gr.Blocks(title="Nepali dress image studio", delete_cache=(600, 1800)) as demo:
    with gr.Column(elem_id="nd-app"):
        gr.Markdown("# Nepali dress image studio\n"
                    + APP_INTRO, elem_id="nd-header")
        with gr.Row(elem_id="nd-layout"):
            with gr.Column(elem_id="nd-controls"):
                prompt_in = gr.Textbox(label="Describe the image", lines=3, max_length=MAX_PROMPT_CHARS,
                                       placeholder="The dress, the person, the place, the light", elem_id="nd-prompt")
                gr.Examples([[e] for e in EXAMPLES], prompt_in, label="Try one of these", elem_id="nd-examples",
                            api_visibility="private")
                category_in = gr.Dropdown(CATEGORY_CHOICES, value=ANY_DRESS, label="Dress", elem_id="nd-dress")
                mode_in = gr.Radio(list(MODES), value=DEFAULT_MODE, label="Mode", elem_id="nd-mode", visible=not KLEIN)
                with gr.Row():
                    gen_btn = gr.Button("Generate", variant="primary", min_width=120, elem_id="nd-generate")
                    cmp_btn = gr.Button("Compare models", min_width=120, elem_id="nd-compare", visible=not KLEIN)
                with gr.Accordion("More settings", open=False, elem_id="nd-more"):
                    model_in = gr.Dropdown(list(MODEL_CHOICES), value=DEFAULT_MODEL, label="Model", visible=not KLEIN)
                    strength_in = gr.Slider(0.0, 1.5, value=DEFAULT_STRENGTH, step=0.05, label="LoRA strength",
                                            visible=not KLEIN or bool(KLEIN_LORA))
                    size_in = gr.Radio(list(SIZES), value=list(SIZES)[0], label="Image size")
                    steps_in = gr.Slider(4, MAX_STEPS, value=MODES[DEFAULT_MODE][1], step=1, label="Steps", visible=not KLEIN)
                    guid_in = gr.Slider(1, 12, value=MODES[DEFAULT_MODE][2], step=0.5, label="Guidance", visible=not KLEIN)
                    seed_in = gr.Number(value=-1, precision=0, label="Seed (-1 = random)", elem_id="nd-seed-in")
                    neg_in = gr.Textbox(value=negative_for(None), lines=3, max_length=MAX_PROMPT_CHARS,
                                        label="Negative prompt (set by the dress)", visible=not KLEIN)
            with gr.Column(elem_id="nd-result"):
                out_img = gr.Image(label="Image", elem_id="nd-stage", format="webp", interactive=False,
                                   buttons=["download", "fullscreen"])
                step_in = gr.Slider(0, MODES[DEFAULT_MODE][1], value=0, step=1, interactive=False, elem_id="nd-slider",
                                    label="Step: from pure noise (0) to the final image")
                out_status = gr.Markdown("Write a prompt or choose an example.", elem_id="nd-status")
                gr.Markdown("The model starts from random noise. At each step it removes a part of the noise, "
                            "guided by your words, until only the picture is left.",
                            elem_id="nd-caption")
                out_prompt = gr.Textbox(label="English prompt sent to the model", lines=6 if KLEIN else 2, interactive=False,
                                        elem_id="nd-english")
                out_seed = gr.Number(label="Seed used", precision=0, interactive=False, elem_id="nd-seed")
        out_gallery = gr.Gallery(label="Comparison (same prompt and seed)", columns=4, visible=False,
                                 object_fit="contain", height="auto", interactive=False, elem_id="nd-gallery")
    out_frames = gr.State([], time_to_live=1800)
    hidden = {"api_visibility": "private"}
    if not KLEIN:                                 # klein has no negative prompt, modes or guidance
        category_in.change(negative_for_label, category_in, neg_in, show_progress="hidden", **hidden)
        mode_in.change(mode_defaults, mode_in, [steps_in, guid_in], show_progress="hidden", **hidden)
    step_in.input(show_step, [out_frames, step_in], out_img, show_progress="hidden", trigger_mode="always_last",
                  concurrency_limit=4, **hidden)
    inputs = [prompt_in, category_in, model_in, strength_in, steps_in, guid_in, seed_in, neg_in, size_in, mode_in]
    # one queue for both buttons: they share one pipeline and its adapter state (GPU_LOCK protects it as well)
    gen_btn.click(None, js=SHOW_RESULT, **hidden)
    gen_btn.click(app_generate, inputs, [out_img, step_in, out_status, out_prompt, out_seed, out_frames],
                  concurrency_id="gpu", concurrency_limit=1, show_progress="hidden", **hidden)
    if not KLEIN:
        cmp_btn.click(None, js=SHOW_RESULT, **hidden)
        cmp_btn.click(app_compare, inputs, [out_gallery, out_status, out_prompt, out_seed], concurrency_id="gpu",
                      show_progress="hidden", **hidden)

# api_open=False: nobody can skip the queue. The queue, the sessions and the image cache have a limit.
demo.queue(api_open=False, max_size=20)
try:
    demo.launch(share=SHARE_LINK, debug=True, auth=(APP_USER, APP_PASSWORD) if APP_PASSWORD else None,
                theme=APP_THEME, css=APP_CSS, ssr_mode=False, footer_links=[], max_file_size="1mb",
                state_session_capacity=40)
finally:
    # Gradio returns normally when you stop this cell. Release the GPU, then stop the notebook.
    release_app()
# Always stop here, also with RUN_FULL_PIPELINE = True: "Run all" must never go on to hours of training.
raise StopNotebook("The app is stopped. Run this cell again to start it. The training stages below did not run.")

# %% [markdown]
# ---
# ## Stage 1: download and inspect the existing Nepal LoRA
#
# **The full pipeline starts here.** The stages below run only if `RUN_FULL_PIPELINE = True` in Setup 2.
# Set `USE_DRIVE = True` there too, so that your work is kept.
#
# We check four things before we continue training:
# 1. **Preserved copy:** download a pinned revision and record a SHA-256 for every file.
# 2. **Training configuration:** the `hparams.yml` and the loss log that the author uploaded.
# 3. **Weights:** format, rank, alpha, target modules, and whether the weights are really trained.
# 4. **Compatibility:** which base model the weights fit. We read this from the tensor shapes,
#    not only from the model card.

# %%
import yaml
from safetensors.torch import load_file
from safetensors import safe_open

full_pipeline_only("Stage 1")

# 1. Preserved copy of the original LoRA (download once with a SHA-256 manifest, or verify it)
ensure_original_copy()

weights_path = ORIGINAL_DIR / LORA_WEIGHT_NAME
print("Weights:", weights_path, f"({weights_path.stat().st_size / 1e6:.1f} MB)")

# Model card metadata
card = (ORIGINAL_DIR / "README.md").read_text(encoding="utf-8") if (ORIGINAL_DIR / "README.md").exists() else ""
card_meta = yaml.safe_load(card.split("---")[1]) if card.startswith("---") else {}
print("Model card base_model:", card_meta.get("base_model"))

# %%
# 2. Training configuration (hparams.yml of the last run) and the loss log
hparam_files = sorted(ORIGINAL_DIR.glob("logs/**/hparams.yml"),
                      key=lambda p: float((re.findall(r"\d+(?:\.\d+)?", p.parent.name) or ["0"])[0]))
train_cfg = yaml.safe_load(hparam_files[-1].read_text()) if hparam_files else {}
print(f"Found {len(hparam_files)} hparams.yml files (runs). The last run is used.\n")
KEY_HPARAMS = ["pretrained_model_name_or_path", "resolution", "rank", "learning_rate", "lr_scheduler",
               "lr_warmup_steps", "max_train_steps", "train_batch_size", "gradient_accumulation_steps",
               "mixed_precision", "center_crop", "random_flip", "snr_gamma", "noise_offset",
               "train_data_dir", "dataset_name", "caption_column", "validation_prompt", "seed"]
for k in KEY_HPARAMS:
    print(f"  {k:32s} {train_cfg.get(k)}")

loss_steps, loss_vals = [], []
try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ev_files = sorted(ORIGINAL_DIR.glob("logs/text2image-fine-tune/events.out.tfevents.*"),
                      key=lambda p: p.stat().st_size)
    if ev_files:
        ea = EventAccumulator(str(ev_files[-1])); ea.Reload()
        if "train_loss" in ea.Tags().get("scalars", []):
            evs = ea.Scalars("train_loss")
            loss_steps = [e.step for e in evs]; loss_vals = [e.value for e in evs]
            smooth = np.convolve(loss_vals, np.ones(20) / 20, mode="valid")
            plt.figure(figsize=(8, 3))
            plt.plot(loss_steps, loss_vals, alpha=0.3, label="train_loss")
            plt.plot(loss_steps[19:], smooth, label="moving average (20)")
            plt.xlabel("step"); plt.ylabel("loss"); plt.title("Original LoRA training loss"); plt.legend()
            plt.show()
            print(f"Logged steps: {len(loss_vals)}, mean loss first 50: {np.mean(loss_vals[:50]):.4f}, "
                  f"last 50: {np.mean(loss_vals[-50:]):.4f}")
except Exception as e:
    print("Could not read the loss log:", e)

# %%
# 3. Weights: format, rank, alpha, target modules, trained or not
with safe_open(str(weights_path), framework="pt") as f:
    file_meta = f.metadata()
raw_sd = load_file(str(weights_path))
fmt = ("kohya" if any(k.startswith("lora_unet_") for k in raw_sd) else
       "diffusers (lora.down / lora.up)" if any(".lora.down." in k for k in raw_sd) else
       "peft (lora_A / lora_B)" if any(".lora_A." in k for k in raw_sd) else "unknown")
components = sorted({k.split(".")[0] for k in raw_sd})
peft_sd = lora_to_peft_keys(raw_sd)
a_keys = [k for k in peft_sd if k.endswith("lora_A.weight")]
modules = sorted({k.rsplit(".lora_", 1)[0] for k in a_keys})
ranks = sorted({peft_sd[k].shape[0] for k in a_keys})
alpha_keys = [k for k in raw_sd if k.endswith(".alpha")]
alpha = float(raw_sd[alpha_keys[0]]) if alpha_keys else None
targets = sorted({"to_out.0" if m.endswith("to_out.0") else m.split(".")[-1] for m in modules})
n_params = sum(v.numel() for v in raw_sd.values())

# effective weight change of each module: ||B @ A|| (scale alpha / rank)
rank = ranks[0]
scale = (alpha / rank) if alpha else 1.0
delta_norms = {}
for m in modules:
    A, B = peft_sd[m + ".lora_A.weight"].float(), peft_sd[m + ".lora_B.weight"].float()
    delta_norms[m] = float(torch.linalg.matrix_norm(B @ A) * scale)
dn = np.array(list(delta_norms.values()))
untrained = int((dn < 1e-6).sum())     # lora_B starts at zero, so ~0 means "never trained"

print("File metadata:     ", file_meta)
print("Format:            ", fmt)
print("Components:        ", components, "(UNet only: the text encoder was not trained)" if components == ["unet"] else "")
print("Tensors / params:  ", len(raw_sd), "/", f"{n_params:,}", f"({raw_sd[next(iter(raw_sd))].dtype})")
print("LoRA modules:      ", len(modules))
print("Rank(s):           ", ranks)
print("Alpha:             ", alpha if alpha else f"not stored -> alpha = rank = {rank} (scale 1.0)")
print("Target modules:    ", targets)
print(f"Weight change ||BA||: mean {dn.mean():.4f}, min {dn.min():.4f}, max {dn.max():.4f}, "
      f"untrained modules {untrained}/{len(dn)}")
for m, v in sorted(delta_norms.items(), key=lambda x: -x[1])[:5]:
    print(f"   largest change  {v:.4f}  {m}")

# %%
# 4. Compatibility: which base model do these weights fit?
xattn = [k for k in a_keys if "attn2.to_k" in k]
ctx_dim = peft_sd[xattn[0]].shape[1] if xattn else None
FAMILY_BY_CTX = {768: "SD 1.x", 1024: "SD 2.x", 2048: "SDXL"}
family = FAMILY_BY_CTX.get(ctx_dim, "unknown")
trained_on = train_cfg.get("pretrained_model_name_or_path") or card_meta.get("base_model")

print(f"Cross-attention width of the weights: {ctx_dim} -> {family}")
print(f"Base model in training config / card:  {trained_on}")
print(f"Base model in this notebook:           {BASE_MODEL}")
problems = []
if family != "SD 1.x":
    problems.append(f"Weights are {family}, but this notebook uses SD 1.5. Change BASE_MODEL.")
if trained_on and trained_on.split("/")[-1] != BASE_MODEL.split("/")[-1]:
    problems.append(f"The LoRA was trained on {trained_on}, not on {BASE_MODEL}.")
if fmt == "kohya":
    problems.append("Kohya format: convert it to diffusers format before Stage 5.")
if len(ranks) != 1:
    problems.append(f"Mixed ranks {ranks}: this notebook expects one rank.")
if untrained:
    problems.append(f"{untrained} modules have no learned change.")
print("\nCOMPATIBILITY:", "OK" if not problems else "PROBLEMS")
for p in problems:
    print("  -", p)
print("\nNote: the previous notebook loaded SDXL (stabilityai/stable-diffusion-xl-base-1.0). "
      "These weights have cross-attention width 768, SDXL needs 2048, so they cannot be used with SDXL.")

info = {
    "repo": LORA_REPO, "revision": LORA_REVISION, "weights_file": LORA_WEIGHT_NAME,
    "sha256": sha256_file(weights_path), "format": fmt, "components": components,
    "rank": rank, "alpha": alpha if alpha else rank, "target_modules": targets,
    "num_modules": len(modules), "num_params": n_params, "family": family,
    "cross_attention_dim": ctx_dim, "trained_on": trained_on, "base_model_used": BASE_MODEL,
    "delta_norm_mean": float(dn.mean()), "untrained_modules": untrained,
    "train_config": {k: train_cfg.get(k) for k in KEY_HPARAMS},
    "logged_loss_steps": len(loss_vals), "problems": problems,
}
STAGE1_JSON.write_text(json.dumps(info, indent=2))
print("\nSaved:", STAGE1_JSON)
del raw_sd, peft_sd

# %% [markdown]
# ### Stage 1 findings (from the inspection of revision `466db6d`)
#
# | Item | Value | What it means for us |
# | ---- | ----- | -------------------- |
# | Base model | SD 1.5 (cross-attention width 768) | We must use SD 1.5. SDXL is not compatible. |
# | Format | diffusers `lora.down` / `lora.up`, UNet only | We can map it to a PEFT adapter directly. The text encoder was not trained. |
# | Rank / alpha | 8 / not stored (= 8, scale 1.0) | We continue with rank 8 and alpha 8, so the learned weights keep their effect. |
# | Targets | `to_q`, `to_k`, `to_v`, `to_out.0` in 32 attention layers (128 modules) | Same targets in our adapter. |
# | Training | 300 steps, batch 1 x 4 accumulation, lr 1e-4 constant, 512 px, fp32, center crop, random flip | A short run (about 1,200 image views). There is a lot of room to learn more. |
# | Loss | mean 0.161 (first 50 steps) -> 0.145 (last 50 steps) | Only a small decrease. The LoRA learned a little, not a lot. |
# | Weights | all 128 modules changed, mean weight change norm 1.01 (max 2.36, in the up-block self-attention) | The weights are really trained (not empty), so it is worth starting from them. |
# | Dataset | `/content/my_dataset` (not published), no validation prompt | We do not know what it learned. Stage 2 tests this. |
#
# The model card says that the LoRA covers culture, architecture, attire and landscapes. It is a
# general "Nepal" LoRA, not a dress LoRA. This is why we continue its training on dress images.

# %% [markdown]
# ---
# ## Stage 2: test the images of the existing LoRA
#
# We generate every dress category with the base model and with the original LoRA. Both use the
# same seeds, so the only difference is the LoRA. We also compute automatic proxy metrics
# (CLIP). The real test is your own review: does the image show the correct garment?

# %%
STAGE2_DIR = EVAL_DIR / "stage2"
full_pipeline_only("Stage 2")
jobs = [{"model": model, "category": cat, "seed": seed, "prompt": prompt, "adapter": adapter,
         "path": str(STAGE2_DIR / model / f"{cat}_s{seed}.png")}
        for cat, prompt in eval_prompts().items() for seed in EVAL_SEEDS[:2]
        for model, adapter in (("base", None), ("original", "original"))]
results = generate_or_reuse(jobs, adapters=[("original", ORIGINAL_DIR)])   # reuses images already on Drive
rows = [{k: j[k] for k in ("model", "category", "seed", "prompt", "path")} | {"nsfw_flag": nsfw}
        for j, (_, nsfw) in zip(jobs, results)]
display(image_grid([img for img, _ in results], cols=4,
                   labels=[f"{j['model']} | {j['category']} | s{j['seed']}" for j in jobs]))

# %%
# Automatic proxy metrics for the base model and the original LoRA
judge = ClipJudge()
stage2 = clip_metrics(pd.DataFrame(rows), judge)
stage2.to_csv(EVAL_DIR / "stage2_metrics.csv", index=False)
display(stage2.groupby("model")[["clip_score", "category_correct", "p_true_category", "nsfw_flag"]].mean().round(3))
display(stage2.pivot_table(index="category", columns="model", values="category_correct", aggfunc="mean"))
free_gpu("pipe", "judge")

# %% [markdown]
# ### Stage 2 review checklist (write your notes here)
#
# For each category, look at the grid and note:
# - Is the garment correct (for example: Daura has the cross-over front and ties; Haku Patasi is
#   black with a red border; the Dhaka topi has the Dhaka pattern)?
# - Does the model show a generic South Asian sari or kurta instead of the Nepali dress?
# - Does the original LoRA improve the dress, or does it only add "Nepal" scenery
#   (temples, mountains, prayer flags)?
# - Which categories fail completely? They need the most training images in Stage 3.
#
# The CLIP numbers are a proxy only. CLIP does not know many Nepali dress names, so a high score
# does not prove authenticity.

# %% [markdown]
# ---
# ## Stage 3: collect our Nepali traditional dress images
#
# Put images in `dataset/raw/<category>/` on Google Drive (one folder per key in `CATEGORIES`).
#
# **Guidelines**
# - Use images that we have the right to use: our own photos, photos from people who gave
#   consent, or openly licensed images (for example Wikimedia Commons). Record the source and
#   the license of every image in `dataset/sources.csv`.
# - Aim for 30 to 100 good images per category. Quality and variety are more important than
#   the number.
# - Include full-body and half-body images, front, side and back views, different people, ages,
#   places and light, and close-ups of fabric details (Dhaka pattern, borders, ties).
# - Do not use AI-generated images, collages, images with large text or watermarks, heavy
#   filters, or very small images (shorter side under 448 px).
# - One dress category per image. If an image shows two categories, do not use it, or crop it.
#
# **The notebook cannot make the dataset for you.** If the category folders are empty, Stage 4
# has nothing to clean and Stage 5 has nothing to train on. The collection report at the end of
# this stage stops the notebook if there are no images.
#
# You can add images in four ways:
# - (a) Copy them to Drive directly, into `MyDrive/nepali_dress_lora/dataset/raw/<category>/`
#   (with `USE_DRIVE = True` in Setup 2).
#   The folder name must be a key of `CATEGORIES` exactly (for example `gunyu_cholo`, not
#   `Gunyu Cholo`).
# - (b) Import a ZIP file with one folder per category.
# - (b2) Download the **public Kaggle dataset "Nepali Cultural Dress and Ornaments"** (on by
#   default, about 860 images). Its box labels name the dress items in each image, so the notebook
#   puts each image in the correct category (Newar, Tharu, Gunyu Cholo) and uses the exact item
#   names in the captions. See the license note in that cell.
# - (c) Download the **Wikimedia Commons starter set** (on by default). It gives about 70 images in
#   3 categories (Dhaka topi, Chaubandi Cholo, Daura Suruwal) and about 140 mixed images in
#   `raw/_unsorted/`. This is enough to test the full pipeline, not enough for good results.
# - (d) Sort the `_unsorted` images into categories with the sorting panel (CLIP suggests a
#   category, you confirm it).

# %%
full_pipeline_only("Stage 3")
for cat in CATEGORIES:
    (RAW_DIR / cat).mkdir(parents=True, exist_ok=True)

SOURCES_FIELDS = ["file", "category", "source", "license", "author", "url"]


def append_sources(rows_):
    new = not SOURCES_CSV.exists()
    with open(SOURCES_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SOURCES_FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows_)


# (b) Optional: import a ZIP with folders named like the CATEGORIES keys.
ZIP_PATH = None     # for example "/content/drive/MyDrive/nepali_dress_photos.zip"
if ZIP_PATH:
    added = []
    with zipfile.ZipFile(ZIP_PATH) as z:
        for name in z.namelist():
            parts = Path(name).parts
            if len(parts) < 2 or Path(name).suffix.lower() not in IMG_EXT:
                continue
            cat = next((p for p in parts[:-1] if p in CATEGORIES), None)
            if cat is None:
                print("skip (folder is not a category):", name)
                continue
            dest = RAW_DIR / cat / Path(name).name
            if not dest.exists():
                dest.write_bytes(z.read(name))
                added.append({"file": str(dest.relative_to(DATASET_DIR)), "category": cat,
                              "source": f"zip:{Path(ZIP_PATH).name}", "license": "", "author": "", "url": ""})
    append_sources(added)
    print(f"Imported {len(added)} images from the ZIP. Fill in their license in {SOURCES_CSV}.")

# %%
# (b2) Public dataset: "Nepali Cultural Dress and Ornaments" (Kaggle, bimarshakhanal).
# About 860 images with YOLO box labels for 24 dress and ornament items: 4 Newar items, 8 Tharu items
# and 12 Brahmin/Chhetri items (in this order in data.yaml, as the dataset page lists them).
# The download needs no Kaggle account.
# LICENSE NOTE: the dataset page says MIT, but its author collected the images from websites, and
# most images carry "photosnepal.com" in their EXIF data. The MIT label cannot give rights that the
# uploader did not have. This is acceptable for private study; check the rights before you publish
# images or a model trained on them. (The Hugging Face set "34data/nepali-cultural-dress-dataset"
# has the same 858 images without labels, so we do not use it.)
import unicodedata
import requests

USE_KAGGLE_DRESS_DATASET = True
KAGGLE_DATASET = "bimarshakhanal/nepali-cultural-dress-and-ornaments"
KAGGLE_DOWNLOAD_URL = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET}"
NEWAR_IDS, THARU_IDS, BC_IDS = range(0, 4), range(4, 12), range(12, 24)
BC_DRESS_ITEMS = {"gunyo", "cholo", "patuki"}       # Brahmin/Chhetri images with these items -> gunyu_cholo


def clean_item_name(name):
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()   # Hāku patāsi -> Haku patasi
    return name.replace("_", " ").strip().lower()


if USE_KAGGLE_DRESS_DATASET:
    zip_path = DATASET_DIR / "_downloads" / (KAGGLE_DATASET.split("/")[1] + ".zip")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        print("Downloading", KAGGLE_DOWNLOAD_URL)
        try:
            # Kaggle answers 404 to the default python-requests User-Agent, so send a descriptive one
            with requests.get(KAGGLE_DOWNLOAD_URL, stream=True, timeout=120,
                              headers={"User-Agent": "NepaliDressLoRA/1.0 (educational research notebook)"}) as r:
                r.raise_for_status()
                tmp = zip_path.with_suffix(".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                tmp.rename(zip_path)
        except Exception as e:
            print("Direct download failed:", e, "- trying kagglehub")
            try:
                import kagglehub
                folder = Path(kagglehub.dataset_download(KAGGLE_DATASET))
                shutil.make_archive(str(zip_path.with_suffix("")), "zip", folder)
            except Exception as e2:
                raise RuntimeError(
                    f"Could not download the Kaggle dataset ({e2}). Download the ZIP by hand from "
                    f"https://www.kaggle.com/datasets/{KAGGLE_DATASET} and save it as {zip_path}, "
                    f"then run this cell again.") from e2
    z = zipfile.ZipFile(zip_path)
    members = set(z.namelist())
    yaml_text = z.read(next(n for n in members if n.endswith("data.yaml"))).decode("utf-8")
    # data.yaml has a typo ("train: ,/train"), so read only the class list
    classes = re.findall(r'"([^"]+)"', re.search(r"names:\s*\[(.*?)\]", yaml_text, re.S).group(1))
    if len(classes) != 24:
        raise RuntimeError(f"Expected 24 classes in the Kaggle dataset, found {len(classes)}: it changed.")
    items_by_id = [clean_item_name(c) for c in classes]

    item_tags = json.loads(ITEM_TAGS_JSON.read_text(encoding="utf-8")) if ITEM_TAGS_JSON.exists() else {}
    known = set(read_csv_safe(SOURCES_CSV, SOURCES_FIELDS)["url"])
    added, per_folder = [], {}
    for label in sorted(n for n in members if n.endswith(".txt") and "/labels/" in n):
        image = label.replace("/labels/", "/images/")[:-4] + ".jpg"
        source_id = f"kaggle:{KAGGLE_DATASET}/{image}"
        if image not in members or source_id in known:
            continue
        ids = {int(l.split()[0]) for l in z.read(label).decode().splitlines() if l.strip()}
        cultures = {("newar" if i in NEWAR_IDS else "tharu" if i in THARU_IDS else "bc") for i in ids}
        if cultures == {"newar"}:
            folder = "newar"
        elif cultures == {"tharu"}:
            folder = "tharu"
        elif cultures == {"bc"} and {items_by_id[i] for i in ids} & BC_DRESS_ITEMS:
            folder = "gunyu_cholo"
        else:
            folder = UNSORTED_DIR.name       # no label, or not clear: sort it with the panel (d)
        name = "kaggle_" + Path(image).name
        dest = RAW_DIR / folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(z.read(image))
        if ids:
            item_tags[name] = sorted({items_by_id[i] for i in ids})
        added.append({"file": str(dest.relative_to(DATASET_DIR)), "category": folder,
                      "source": f"kaggle:{KAGGLE_DATASET}",
                      "license": "MIT (dataset label; images collected from websites, see note)",
                      "author": "dataset: Bimarsha Khanal", "url": source_id})
        per_folder[folder] = per_folder.get(folder, 0) + 1
    ITEM_TAGS_JSON.write_text(json.dumps(item_tags, indent=1, ensure_ascii=False), encoding="utf-8")
    append_sources(added)
    print(f"Kaggle dataset: added {len(added)} images:", per_folder)
    print(f"Item labels for {len(item_tags)} images saved to {ITEM_TAGS_JSON} (used in the captions).")

# %%
# (c) Wikimedia Commons starter set. These Commons categories were checked by hand (December 2026).
# Only openly licensed files are downloaded; the license and author of each file go to sources.csv.
# Mixed categories go to raw/_unsorted/: sort them with the panel in the next cell.
import time
import requests
from urllib.parse import urlparse

USE_COMMONS_STARTER = True
COMMONS_CATEGORIES = {
    "daura_suruwal":   ["Category:Daura-Suruwal"],                    # about 6 files
    "dhaka_topi":      ["Category:Dhaka topi"],                       # about 43 files
    "chaubandi_cholo": ["Category:Chaubandi Cholo"],                  # about 24 files
    "_unsorted":       ["Category:Traditional clothing of Nepal",     # about 100 mixed files
                        "Category:National costumes of Nepal",        # about 25 mixed files
                        "Category:Saris in Nepal"],                   # about 10 mixed files
}
COMMONS_MAX_PER_FOLDER = 200
# Wikimedia asks scripts to give a contact in the User-Agent (an email or a project URL).
# Without it the download still works, but Wikimedia may limit it more.
COMMONS_CONTACT = ""
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
COMMONS_THUMB_WIDTHS = (1280, 960, 500, 330)   # standard Wikimedia thumbnail sizes


def commons_get(session, url, **kw):
    """GET with Wikimedia rate limits: wait for a short Retry-After, give up on a long one."""
    for _ in range(6):
        r = session.get(url, timeout=60, **kw)
        if r.status_code not in (429, 503):
            return r
        wait = int(r.headers.get("Retry-After", "10") or 10)
        if wait > 120:
            return r
        time.sleep(wait + 1)
    return r


def commons_thumb_url(ii):
    """URL of a scaled thumbnail. Wikimedia blocks scripts from the original files (HTTP 429),
    so we never download the original. None if no thumbnail has a short side of 448 px or more."""
    w, h, url = ii.get("width", 0), ii.get("height", 0), ii.get("url", "").split("?")[0]
    if "/wikipedia/commons/" not in url:
        return None
    for tw in COMMONS_THUMB_WIDTHS:
        if tw < w:
            if min(tw, round(h * tw / w)) < 448:
                return None
            head, name = url.rsplit("/", 1)
            return head.replace("/wikipedia/commons/", "/wikipedia/commons/thumb/") + f"/{name}/{tw}px-{name}"
    return None


def commons_files(session, category):
    params = {"action": "query", "format": "json", "generator": "categorymembers", "gcmtitle": category,
              "gcmtype": "file", "gcmlimit": 50, "prop": "imageinfo", "iiprop": "url|extmetadata|size"}
    while True:
        data = commons_get(session, COMMONS_API, params=params).json()
        yield from data.get("query", {}).get("pages", {}).values()
        if "continue" not in data:
            return
        params.update(data["continue"])


if USE_COMMONS_STARTER:
    session = requests.Session()
    contact = f"; {COMMONS_CONTACT}" if COMMONS_CONTACT else ""
    session.headers["User-Agent"] = (f"NepaliDressLoRA/1.0 (educational research notebook{contact}) "
                                     f"python-requests/{requests.__version__}")
    known = set(read_csv_safe(SOURCES_CSV, SOURCES_FIELDS)["url"])
    print("Downloading slowly (about 1 to 5 s per image) to respect the Wikimedia rate limits.")
    n_failed = 0
    for folder, commons_cats in COMMONS_CATEGORIES.items():
        (RAW_DIR / folder).mkdir(parents=True, exist_ok=True)
        added = []
        for ccat in commons_cats:
            for page in commons_files(session, ccat):
                if len(added) >= COMMONS_MAX_PER_FOLDER:
                    break
                ii = (page.get("imageinfo") or [{}])[0]
                page_url = ii.get("descriptionurl", "")
                lic = ii.get("extmetadata", {}).get("LicenseShortName", {}).get("value", "")
                suffix = Path(urlparse(ii.get("url", "")).path).suffix.lower()
                url = commons_thumb_url(ii)
                if not url or not lic or page_url in known or suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
                    continue
                r = commons_get(session, url)
                time.sleep(1.0)
                if not r.ok or not r.headers.get("content-type", "").startswith("image/"):
                    n_failed += 1
                    continue
                stem = re.sub(r"[^\w-]", "_", Path(page["title"][5:]).stem)[:80]
                dest = RAW_DIR / folder / f"commons_{stem}{suffix}"
                dest.write_bytes(r.content)
                known.add(page_url)
                author = re.sub("<[^>]+>", "", ii.get("extmetadata", {}).get("Artist", {}).get("value", "")).strip()
                added.append({"file": str(dest.relative_to(DATASET_DIR)), "category": folder,
                              "source": "wikimedia-commons", "license": lic, "author": author[:200], "url": page_url})
                if len(added) % 10 == 0:
                    print(f"  {folder}: {len(added)} ...")
        append_sources(added)      # saved per folder, so an interrupted run keeps its work
        print(f"{folder:16s} downloaded {len(added)} new images")
    if n_failed:
        print(f"{n_failed} downloads failed (rate limit). Run this cell again later: it fetches only the missing ones.")
    print("Sources and licenses:", SOURCES_CSV)

# %%
# (d) Sort raw/_unsorted/ into categories. CLIP suggests a category; you confirm or change it.
# Pick "reject" for images without a clear traditional dress (they move to raw/_rejected/).
# ACCEPT_CLIP_ABOVE: set for example 0.8 to move confident suggestions without the panel.
import io
import ipywidgets as widgets

ACCEPT_CLIP_ABOVE = None
KEEP, REJECT = "(keep unsorted)", "reject"
OTHER_TEXT = "a photo of people in modern everyday clothes, no traditional dress"


def move_raw_image(src, folder):
    dest_dir = RAW_DIR / folder
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    shutil.move(str(src), str(dest))
    if SOURCES_CSV.exists():          # keep sources.csv in step with the new location
        src_df = read_csv_safe(SOURCES_CSV, SOURCES_FIELDS)
        mask = src_df["file"] == str(src.relative_to(DATASET_DIR))
        src_df.loc[mask, "file"] = str(dest.relative_to(DATASET_DIR))
        src_df.loc[mask, "category"] = folder
        src_df.to_csv(SOURCES_CSV, index=False)


unsorted = sorted(p for p in UNSORTED_DIR.glob("*") if p.suffix.lower() in IMG_EXT)
if not unsorted:
    print("raw/_unsorted/ is empty. Nothing to sort.")
else:
    judge = ClipJudge()
    cats = list(CATEGORIES)
    texts = [CATEGORIES[c]["phrase"] for c in cats] + [OTHER_TEXT]
    suggestions = []
    for i in range(0, len(unsorted), 32):
        imgs = [Image.open(p).convert("RGB") for p in unsorted[i:i + 32]]
        probs = (100.0 * judge.image_emb(imgs) @ judge.text_emb(texts).T).softmax(-1).cpu()
        for pr in probs:
            j = int(pr.argmax())
            suggestions.append((cats[j] if j < len(cats) else REJECT, float(pr[j])))
    free_gpu("judge")

    if ACCEPT_CLIP_ABOVE:
        moved = 0
        for p, (sug, conf) in zip(unsorted, suggestions):
            if conf >= ACCEPT_CLIP_ABOVE:
                move_raw_image(p, sug if sug != REJECT else REJECTED_DIR.name); moved += 1
        print(f"Moved {moved} images with CLIP confidence >= {ACCEPT_CLIP_ABOVE}. Run this cell again for the rest.")
    else:
        cards, choices = [], []
        for p, (sug, conf) in zip(unsorted, suggestions):
            th = Image.open(p).convert("RGB"); th.thumbnail((170, 170))
            buf = io.BytesIO(); th.save(buf, format="JPEG", quality=85)
            dd = widgets.Dropdown(options=[KEEP, *cats, REJECT], value=sug if conf >= 0.5 else KEEP,
                                  layout=widgets.Layout(width="175px"))
            choices.append((p, dd))
            cards.append(widgets.VBox([widgets.Image(value=buf.getvalue(), format="jpeg", width=170),
                                       widgets.HTML(f"<small>{p.name[:28]}<br>CLIP: {sug} {conf:.2f}</small>"), dd]))
        status = widgets.HTML()
        button = widgets.Button(description="Move the sorted images", button_style="primary",
                                layout=widgets.Layout(width="260px"))

        def on_move(_):
            moved = 0
            for p, dd in choices:
                if dd.value != KEEP and p.exists():
                    move_raw_image(p, dd.value if dd.value != REJECT else REJECTED_DIR.name); moved += 1
            status.value = f"<b>Moved {moved} images.</b> Run the collection report cell next."

        button.on_click(on_move)
        print(f"{len(unsorted)} unsorted images. Check each suggestion (pre-selected when CLIP "
              f"confidence >= 0.5), then click the button.")
        display(widgets.VBox([widgets.GridBox(cards, layout=widgets.Layout(
            grid_template_columns="repeat(5, 185px)", grid_gap="6px")), button, status]))

# %%
# Collection report. It stops here if there is nothing to train on.
def count_images(folder):
    return sum(1 for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXT) if Path(folder).exists() else 0


counts = {c: count_images(RAW_DIR / c) for c in CATEGORIES}
print(f"Images in {RAW_DIR}:")
for c, n in counts.items():
    status = "OK" if n >= 30 else "few (aim for 30+)" if n >= 10 else "too few (<10)" if n > 0 else "EMPTY"
    print(f"  {c:16s} {n:4d}  {status}")
print(f"  {'_unsorted':16s} {count_images(UNSORTED_DIR):4d}  (not used for training until sorted)")
print("Total in category folders:", sum(counts.values()))

# images that are in the wrong place (they are not used)
special = set(CATEGORIES) | {UNSORTED_DIR.name, REJECTED_DIR.name}
misplaced = {}
for p in RAW_DIR.rglob("*"):
    if p.suffix.lower() in IMG_EXT and p.relative_to(RAW_DIR).parts[0] not in special:
        top = p.relative_to(RAW_DIR).parts[0] if len(p.relative_to(RAW_DIR).parts) > 1 else "(raw/ itself)"
        misplaced[top] = misplaced.get(top, 0) + 1
if misplaced:
    print("\nNOT USED - images in folders that are not category keys:")
    for folder, n in misplaced.items():
        print(f"  raw/{folder}: {n} images  -> rename or move the folder to one of: {', '.join(CATEGORIES)}")
colab_local = [p for p in Path("/content").glob("**/*") if p.suffix.lower() in IMG_EXT
               and "drive" not in p.parts and "sample_data" not in p.parts][:5] if Path("/content").exists() else []
if colab_local:
    print("\nNOT USED - images uploaded to the Colab session disk (they are lost on disconnect):")
    for p in colab_local:
        print("  ", p)
    print(f"  Move them to {RAW_DIR}/<category>/ on Drive.")

if sum(counts.values()) == 0:
    raise RuntimeError(
        f"No images in any category folder.\n"
        f"Add images to {RAW_DIR}/<category>/ (category = a key of CATEGORIES, for example "
        f"{RAW_DIR}/gunyu_cholo/), or set USE_KAGGLE_DRESS_DATASET = True and USE_COMMONS_STARTER = True, "
        f"run cells (b2) and (c) again, then sort "
        f"raw/_unsorted/ with cell (d). Then run this report again.")
empty = [c for c, n in counts.items() if n == 0]
if empty:
    print(f"\nNote: {len(empty)} categories have no images ({', '.join(empty)}). Training will not teach "
          f"these dresses. Stage 6 still tests them, so you can see the gap.")

# %% [markdown]
# ---
# ## Stage 4: clean, categorize and caption the dataset
#
# **Clean:** remove corrupt files, small images, extreme aspect ratios (banners, collages) and
# near-duplicates (perceptual hash). Fix the EXIF rotation, convert to RGB, and resize so that the
# shorter side is 512 px.
#
# **Categorize:** the folder gives the category. CLIP then flags images that look like a
# different category, so that you can check them by hand (it does not move anything).
#
# **Caption:** caption = the exact category phrase (the correct dress names) + a short automatic
# description from BLIP (pose, place, colors). The dress names are the words that we want the
# model to learn. You can correct any caption in `dataset/captions.csv` (column `caption_edited`);
# your edits are kept when you run this stage again.
#
# **Hold-out:** we keep 3 real images per category out of training. Stage 6 compares the generated
# images with these real images.

# %%
import imagehash

full_pipeline_only("Stage 4")
MIN_SIDE = 448
MAX_ASPECT = 2.5
PHASH_MAX_DIST = 5          # smaller = stricter duplicate test
HOLDOUT_PER_CATEGORY = 3    # only for categories with at least 10 clean images

FORCE_STAGE4 = False        # True = clean and caption again even if nothing changed

n_raw = sum(1 for c in CATEGORIES for p in (RAW_DIR / c).rglob("*") if p.suffix.lower() in IMG_EXT)
if n_raw == 0:
    raise RuntimeError(f"No images in {RAW_DIR}/<category>/. Complete Stage 3 first "
                       f"(its collection report shows what is missing).")

# Restart safety: a fingerprint of the raw images and the settings. If a complete Stage 4 run
# (cleaning + captions) already used the same fingerprint, its results on Drive are reused.
STAGE4_STAMP, CLEAN_REPORT = DATASET_DIR / "stage4_done.json", DATASET_DIR / "clean_report.csv"
_raw_list = sorted(f"{p.relative_to(RAW_DIR)}:{p.stat().st_size}" for c in CATEGORIES
                   for p in (RAW_DIR / c).rglob("*") if p.suffix.lower() in IMG_EXT)
stage4_key = hashlib.sha1("\n".join(_raw_list + [repr((MIN_SIDE, MAX_ASPECT, PHASH_MAX_DIST, HOLDOUT_PER_CATEGORY,
                                                      RESOLUTION, sorted(CATEGORIES)))]).encode()).hexdigest()
STAGE4_DONE = (not FORCE_STAGE4 and STAGE4_STAMP.exists() and CLEAN_REPORT.exists()
               and (PROC_DIR / "metadata.jsonl").exists()
               and json.loads(STAGE4_STAMP.read_text()).get("key") == stage4_key)
if (not STAGE4_DONE and not FORCE_STAGE4 and not STAGE4_STAMP.exists() and CLEAN_REPORT.exists()
        and (PROC_DIR / "metadata.jsonl").exists() and CAPTIONS_CSV.exists()):
    # results from an older notebook version (no stamp yet): accept them if they cover exactly
    # the current raw images (kept + rejected), then stamp them
    _done_raw = (set(read_csv_safe(CLEAN_REPORT, ["raw"])["raw"])
                 | set(read_csv_safe(DATASET_DIR / "rejected.csv", ["raw"])["raw"]))
    _now_raw = {s.rsplit(":", 1)[0] for s in _raw_list}
    if _done_raw == _now_raw and len(read_csv_safe(CAPTIONS_CSV, ["file"])) > 0:
        STAGE4_STAMP.write_text(json.dumps({"key": stage4_key, "adopted_from_older_run": True,
                                            "finished_utc": utc_now()}))
        STAGE4_DONE = True

if STAGE4_DONE:
    kept = pd.read_csv(CLEAN_REPORT, keep_default_na=False).to_dict("records")
    rejected = read_csv_safe(DATASET_DIR / "rejected.csv", ["raw", "reason"]).to_dict("records")
    print("Stage 4 is already done for these raw images: cleaned images, captions and metadata on Drive "
          "are reused. Set FORCE_STAGE4 = True to redo it.")
else:
    STAGE4_STAMP.unlink(missing_ok=True)     # a partial run must not look complete
    shutil.rmtree(PROC_DIR, ignore_errors=True); shutil.rmtree(HOLDOUT_DIR, ignore_errors=True)
    PROC_DIR.mkdir(parents=True); HOLDOUT_DIR.mkdir(parents=True)

    kept, rejected, hashes = [], [], []
    for cat in CATEGORIES:
        for p in sorted((RAW_DIR / cat).rglob("*")):
            if p.suffix.lower() not in IMG_EXT:
                continue
            rel = str(p.relative_to(RAW_DIR))
            try:
                with Image.open(p) as im:
                    im.verify()
                im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            except Exception as e:
                rejected.append({"raw": rel, "reason": f"corrupt: {e}"}); continue
            w, h = im.size
            if min(w, h) < MIN_SIDE:
                rejected.append({"raw": rel, "reason": f"too small {w}x{h}"}); continue
            if max(w, h) / min(w, h) > MAX_ASPECT:
                rejected.append({"raw": rel, "reason": f"aspect {max(w, h) / min(w, h):.1f}"}); continue
            ph = imagehash.phash(im)
            dup = next((r for r, hh in hashes if ph - hh <= PHASH_MAX_DIST), None)
            if dup:
                rejected.append({"raw": rel, "reason": f"duplicate of {dup}"}); continue
            hashes.append((rel, ph))
            s = RESOLUTION / min(w, h)
            im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
            name = f"{cat}_{hashlib.sha1(rel.encode()).hexdigest()[:10]}.jpg"   # stable name for caption edits
            kept.append({"raw": rel, "file": name, "category": cat, "image": im})

    # hold-out split
    rng = random.Random(0)
    for cat in CATEGORIES:
        items = [k for k in kept if k["category"] == cat]
        n_hold = HOLDOUT_PER_CATEGORY if len(items) >= 10 else 0
        for k in rng.sample(items, n_hold):
            k["split"] = "holdout"
    for k in kept:
        k.setdefault("split", "train")
        out_dir = PROC_DIR if k["split"] == "train" else HOLDOUT_DIR / k["category"]
        out_dir.mkdir(parents=True, exist_ok=True)
        k["image"].save(out_dir / k["file"], quality=95)
        k["path"] = str(out_dir / k["file"])
        del k["image"]               # keep RAM low; the next cells read the files from disk
    pd.DataFrame(rejected, columns=["raw", "reason"]).to_csv(DATASET_DIR / "rejected.csv", index=False)

print(f"Kept {len(kept)} images ({sum(k['split'] == 'train' for k in kept)} train, "
      f"{sum(k['split'] == 'holdout' for k in kept)} hold-out). Rejected {len(rejected)}.")
display(pd.DataFrame([{"category": c,
                       "train": sum(k["category"] == c and k["split"] == "train" for k in kept),
                       "holdout": sum(k["category"] == c and k["split"] == "holdout" for k in kept)}
                      for c in CATEGORIES]))
if rejected:
    display(pd.DataFrame(rejected).head(20))
if not any(k["split"] == "train" for k in kept):
    raise RuntimeError("All images were rejected (see the table above). Add larger, unique images in Stage 3.")
few = [c for c in CATEGORIES if 0 < sum(k["category"] == c and k["split"] == "train" for k in kept) < 10]
if few:
    print(f"Warning: fewer than 10 training images in {', '.join(few)}. The model will learn little about them.")

# %%
# Categorize: flag images that CLIP assigns to a different category (check them by hand)
# The CLIP results are saved in clean_report.csv, so a second run shows the same flags without CLIP.
# (A report of an older notebook version has no clip_p_pred column: then CLIP runs one more time.)
to_check = [k for k in kept if k.get("clip_p_pred") in (None, "")]
if to_check:
    judge = ClipJudge()
    for i in range(0, len(to_check), 32):
        chunk = to_check[i:i + 32]
        cats, probs = judge.category_probs([Image.open(k["path"]).convert("RGB") for k in chunk])
        for k, pr in zip(chunk, probs):
            k["clip_pred"], k["clip_p_pred"] = cats[int(pr.argmax())], float(pr.max())
            k["clip_p_own"] = float(pr[cats.index(k["category"])])
    free_gpu("judge")
    if STAGE4_DONE:
        pd.DataFrame(kept).to_csv(CLEAN_REPORT, index=False)
flagged = [k for k in kept if is_flagged(k["category"], k["clip_pred"], k["clip_p_pred"])]
print(f"{len(flagged)} images look like another category. Check them, move wrong ones to the "
      f"correct raw/<category> folder, then run Stage 4 again.")
if flagged:
    display(image_grid([Image.open(k["path"]) for k in flagged[:24]], cols=6,
                       labels=[f"{k['category']}->{k['clip_pred']}" for k in flagged[:24]], cell=200))
    for k in flagged:
        print(f"   {k['raw']:60s} folder={k['category']:14s} clip={k['clip_pred']}")

# %%
# Caption: category phrase + BLIP description. Edits in captions.csv are kept.
from transformers import BlipProcessor, BlipForConditionalGeneration

item_tags = json.loads(ITEM_TAGS_JSON.read_text(encoding="utf-8")) if ITEM_TAGS_JSON.exists() else {}
WRONG_CULTURE_WORDS = (r"\b(indian|india|thai|thailand|chinese|japanese|korean|tibetan|bhutanese|pakistani|"
                       r"bangladeshi|sri lankan|vietnamese|indonesian|burmese|mongolian|asian|african|"
                       r"mexican|arab|arabic|hindu|bollywood)\b")
TAG_CAPTION_PREFIX = {"newar": "a person in traditional Newar dress of Nepal",
                      "tharu": "a person in traditional Tharu dress of Nepal",
                      "gunyu_cholo": "a Nepali girl in traditional gunyu cholo dress"}

CAPTION_FIELDS = ["file", "category", "raw", "auto_caption", "caption_edited"]
old = read_csv_safe(CAPTIONS_CSV, CAPTION_FIELDS)      # an empty file from an earlier run is fine
edited = {r["file"]: r["caption_edited"] for _, r in old.iterrows() if str(r["caption_edited"]).strip()}

if STAGE4_DONE:
    # BLIP already ran for these images: reuse its captions, apply any edits made since then
    cap_rows = old.to_dict("records")
else:
    blip_name = "Salesforce/blip-image-captioning-large"
    blip_rev = "353689b859fcf0523410b1806dace5fb46ecdf41"
    blip_proc = BlipProcessor.from_pretrained(blip_name, revision=blip_rev)
    blip = BlipForConditionalGeneration.from_pretrained(blip_name, revision=blip_rev, use_safetensors=True,
                                                        torch_dtype=torch.float16).to(DEVICE).eval()
    train_items = [k for k in kept if k["split"] == "train"]
    for i in range(0, len(train_items), 16):
        chunk = train_items[i:i + 16]
        inputs = blip_proc(images=[Image.open(k["path"]).convert("RGB") for k in chunk],
                           text=["a photograph of"] * len(chunk),
                           return_tensors="pt").to(DEVICE, torch.float16)
        with torch.no_grad():
            out = blip.generate(**inputs, max_new_tokens=30)
        for k, txt in zip(chunk, blip_proc.batch_decode(out, skip_special_tokens=True)):
            desc = re.sub(r"^a photograph of\s*", "", txt.strip())
            # BLIP often calls Nepali dress "indian" or "thai"; that would teach the wrong culture
            desc = re.sub(WRONG_CULTURE_WORDS, "", desc, flags=re.I)
            desc = re.sub(r"\s{2,}", " ", desc).strip(" ,")
            items = item_tags.get(Path(k["raw"]).name)
            if items and k["category"] in TAG_CAPTION_PREFIX:
                # labeled dataset: use the exact item names (correct for men and women)
                k["auto_caption"] = f"a photo of {TAG_CAPTION_PREFIX[k['category']]}, with {', '.join(items)}, {desc}"
            else:
                k["auto_caption"] = f"a photo of a {CATEGORIES[k['category']]['phrase']}, {desc}"
    free_gpu("blip")
    cap_rows = [{"file": k["file"], "category": k["category"], "raw": k["raw"],
                 "auto_caption": k["auto_caption"], "caption_edited": edited.get(k["file"], "")}
                for k in train_items]
    pd.DataFrame(cap_rows, columns=CAPTION_FIELDS).to_csv(CAPTIONS_CSV, index=False)   # header even if empty

tmp_meta = PROC_DIR / "metadata.jsonl.part"
with open(tmp_meta, "w", encoding="utf-8") as f:
    for r in cap_rows:
        text = str(r["caption_edited"]).strip() or r["auto_caption"]
        f.write(json.dumps({"file_name": r["file"], "text": text, "category": r["category"]}) + "\n")
os.replace(tmp_meta, PROC_DIR / "metadata.jsonl")
print(f"Wrote {len(cap_rows)} captions ({len(edited)} edited by hand). Examples:")
for r in cap_rows[:5]:
    print("  ", r["file"], "->", str(r["caption_edited"]).strip() or r["auto_caption"])
if not STAGE4_DONE:
    pd.DataFrame(kept).to_csv(CLEAN_REPORT, index=False)
    # written last: marks Stage 4 as complete for this fingerprint
    STAGE4_STAMP.write_text(json.dumps({"key": stage4_key, "train_images": len(cap_rows),
                                        "finished_utc": utc_now()}))

# %% [markdown]
# ---
# ## Stage 5: continue LoRA training from the learned weights
#
# 1. Load the SD 1.5 UNet, VAE and text encoder (frozen, fp16).
# 2. Add a trainable LoRA adapter with the **same** rank, alpha and target modules as the original.
# 3. Cast the LoRA parameters to fp32, then copy the **learned weights** of the original LoRA into
#    them. The notebook checks every tensor (all 256 must match exactly) before training starts.
#    A normal new LoRA starts with `lora_B = 0`; ours starts from the original LoRA's result.
# 4. Train only the LoRA parameters. Save a checkpoint to Drive every 250 steps. If Colab
#    disconnects, run this stage again: it continues from the last checkpoint, with the same sample
#    order and random numbers.
#
# Each training run has its own folder, `checkpoints/run_NNN_<fingerprint>/`. The fingerprint is a hash
# of the training images, the captions, the start weights and the settings. A run continues only if its
# fingerprint is the same. If you change something, or set `FORCE_RETRAIN = True`, a new run starts from
# the original LoRA.
#
# **Changes from the original training run, and why**
# - `random_flip = False`: some garments are not symmetric (the Daura ties, the Ghalek crossing),
#   and a flip teaches the wrong side.
# - `snr_gamma = 5`: Min-SNR loss weighting, more stable training.
# - Cosine learning rate with warm-up instead of constant, and fp16 mixed precision with fp32
#   LoRA weights (faster on a T4, the same quality).
# - Rank 8 is kept. A different rank cannot start from the learned weights.

# %%
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from peft import LoraConfig
from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import (AutoencoderKL, DDPMScheduler, UNet2DConditionModel, StableDiffusionPipeline,
                       DPMSolverMultistepScheduler)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import compute_snr, cast_training_params

full_pipeline_only("Stage 5")
# ---- training settings
MAX_TRAIN_STEPS   = 1000     # optimizer steps; 1000 x 4 = 4000 image views (about 1 hour on a T4)
TRAIN_BATCH_SIZE  = 1
GRAD_ACCUM        = 4        # effective batch 4, same as the original run
LEARNING_RATE     = 1e-4
LR_SCHEDULER      = "cosine"
LR_WARMUP_STEPS   = 50
SNR_GAMMA         = 5.0      # None to turn off
NOISE_OFFSET      = 0.0
CENTER_CROP       = True     # same as the original run; False = random crop
RANDOM_FLIP       = False    # see the note above
CAPTION_DROPOUT   = 0.05     # some empty captions keep the unconditional model working
GRADIENT_CHECKPOINTING = True
CHECKPOINT_EVERY  = 250
KEEP_CHECKPOINTS  = 2
VALIDATE_EVERY    = 250
VALIDATION_CATEGORIES = ["newar", "gunyu_cholo"]
BALANCE_CATEGORIES = True    # sample small categories more often (the Newar set is much larger)
SEED = 42

FORCE_RETRAIN = False        # True = train again even if a finished fine-tuned LoRA exists

info = load_stage1_info()
if info["problems"]:
    raise RuntimeError(f"Stage 1 found problems: {info['problems']}")
verify_original_copy()

# Restart safety: skip Stage 5 when the final LoRA of a finished run is already on Drive.
STAGE5_SETTINGS = {k: globals()[k] for k in (
    "BASE_MODEL", "BASE_REVISION", "RESOLUTION", "MAX_TRAIN_STEPS", "TRAIN_BATCH_SIZE", "GRAD_ACCUM", "LEARNING_RATE",
    "LR_SCHEDULER", "LR_WARMUP_STEPS", "SNR_GAMMA", "NOISE_OFFSET", "CENTER_CROP", "RANDOM_FLIP", "CAPTION_DROPOUT",
    "BALANCE_CATEGORIES", "SEED")}
_cfg = FINETUNED_DIR / "training_config.json"
_done = json.loads(_cfg.read_text()) if lora_complete(FINETUNED_DIR) else {}
STAGE5_DONE = not FORCE_RETRAIN and _done.get("steps", 0) >= MAX_TRAIN_STEPS
if STAGE5_DONE:
    print(f"Stage 5 is already done ({_done['steps']} steps, finished {_done.get('finished_utc')}). "
          f"Skipping all Stage 5 cells. Set FORCE_RETRAIN = True to train again.")
    if _done["weights_sha256"] == RELEASE_SHA256["results/finetuned_lora/pytorch_lora_weights.safetensors"]:
        print("Note: these weights are the released v1 LoRA of this project.")
if not STAGE5_DONE or (_done.get("run_fingerprint") and (PROC_DIR / "metadata.jsonl").exists()):
    stage5_key = run_fingerprint(training_files(PROC_DIR / "metadata.jsonl"), [info["sha256"]], STAGE5_SETTINGS)
    if STAGE5_DONE and _done["run_fingerprint"] != stage5_key:
        print("WARNING: the data, the start weights or the settings are not the same as in that run. "
              "Set FORCE_RETRAIN = True to train with the new ones.")

if not STAGE5_DONE:
    RUN5_DIR = open_run(CKPT_DIR, stage5_key, STAGE5_SETTINGS, force=FORCE_RETRAIN)
    print("Training run:", RUN5_DIR)
    if any(CKPT_DIR.glob("step_*")):
        print(f"Note: the step_* folders directly in {CKPT_DIR} are from an older notebook version. They are not used.")
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    tokenizer = CLIPTokenizer.from_pretrained(BASE_MODEL, subfolder="tokenizer", revision=BASE_REVISION)
    text_encoder = CLIPTextModel.from_pretrained(BASE_MODEL, subfolder="text_encoder", revision=BASE_REVISION,
                                                 torch_dtype=torch.float16).to(DEVICE)
    vae = AutoencoderKL.from_pretrained(BASE_MODEL, subfolder="vae", revision=BASE_REVISION,
                                        torch_dtype=torch.float16).to(DEVICE)
    unet = UNet2DConditionModel.from_pretrained(BASE_MODEL, subfolder="unet", revision=BASE_REVISION,
                                                torch_dtype=torch.float16).to(DEVICE)
    noise_scheduler = DDPMScheduler.from_pretrained(BASE_MODEL, subfolder="scheduler", revision=BASE_REVISION)
    freeze(text_encoder, vae, unet)

    # trainable adapter with the same shape as the original LoRA
    unet.add_adapter(LoraConfig(r=info["rank"], lora_alpha=info["alpha"], init_lora_weights="gaussian",
                                target_modules=info["target_modules"]))
    cast_training_params(unet, dtype=torch.float32)       # LoRA params -> fp32 BEFORE loading the weights

    # start from the last complete checkpoint if there is one, else from the original LoRA
    resume_from = last_checkpoint(RUN5_DIR)
    init_file = (resume_from or ORIGINAL_DIR) / "pytorch_lora_weights.safetensors"
    n_loaded = load_lora_into_unet(unet, init_file)
    print(f"Initialized the trainable adapter from {init_file}: {n_loaded} tensors, all verified equal.")

    lora_params = [p for p in unet.parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in lora_params)
    print(f"Trainable LoRA parameters: {sum(p.numel() for p in lora_params):,} "
          f"(base UNet frozen: {sum(p.numel() for p in unet.parameters() if not p.requires_grad):,})")
    if GRADIENT_CHECKPOINTING:
        unet.enable_gradient_checkpointing()

# %%
class DressDataset(Dataset):
    def __init__(self, folder):
        self.folder = Path(folder)
        self.rows = [json.loads(l) for l in open(self.folder / "metadata.jsonl", encoding="utf-8")]
        tf = [T.Resize(RESOLUTION, interpolation=T.InterpolationMode.LANCZOS),
              T.CenterCrop(RESOLUTION) if CENTER_CROP else T.RandomCrop(RESOLUTION)]
        if RANDOM_FLIP:
            tf.append(T.RandomHorizontalFlip())
        self.tf = T.Compose(tf + [T.ToTensor(), T.Normalize([0.5], [0.5])])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(self.folder / r["file_name"]).convert("RGB")
        text = "" if random.random() < CAPTION_DROPOUT else r["text"]
        ids = tokenizer(text, max_length=tokenizer.model_max_length, padding="max_length",
                        truncation=True, return_tensors="pt").input_ids[0]
        return {"pixel_values": self.tf(img), "input_ids": ids}


if not STAGE5_DONE:
    train_ds = DressDataset(PROC_DIR)
    if len(train_ds) == 0:
        raise RuntimeError(f"{PROC_DIR / 'metadata.jsonl'} lists 0 images: Stage 4 found no usable images. "
                           f"Add images to {RAW_DIR}/<category>/ (Stage 3), then run Stage 4 again.")
    from collections import Counter
    cat_counts = Counter(r["category"] for r in train_ds.rows)
    weights = [cat_counts[r["category"]] ** -0.5 for r in train_ds.rows]       # square-root balancing
    sampler = ResumableSampler(len(train_ds), SEED, weights if BALANCE_CATEGORIES else None)
    # num_workers=0: the sampler position is then exactly the number of images that were used
    loader = DataLoader(train_ds, batch_size=TRAIN_BATCH_SIZE, sampler=sampler, num_workers=0, drop_last=True,
                        generator=torch.Generator())     # its own generator: a new iterator must not change the global one
    print("Images per category:", dict(cat_counts))
    print(f"Training images: {len(train_ds)}; image views planned: "
          f"{MAX_TRAIN_STEPS * GRAD_ACCUM * TRAIN_BATCH_SIZE} "
          f"(about {MAX_TRAIN_STEPS * GRAD_ACCUM * TRAIN_BATCH_SIZE / len(train_ds):.1f} epochs)")

    optimizer = torch.optim.AdamW(lora_params, lr=LEARNING_RATE, betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8)
    lr_sched = get_scheduler(LR_SCHEDULER, optimizer=optimizer, num_warmup_steps=LR_WARMUP_STEPS,
                             num_training_steps=MAX_TRAIN_STEPS)
    scaler = torch.amp.GradScaler("cuda")
    global_step = n_skipped = n_overflow = 0
    loss_log = []
    if resume_from:
        state = torch.load(resume_from / "state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"]); lr_sched.load_state_dict(state["lr_scheduler"])
        scaler.load_state_dict(state["scaler"]); global_step = state["step"]; loss_log = state["loss_log"]
        sampler.drawn = state["samples_drawn"]; set_rng_state(state["rng"])
        n_skipped, n_overflow = state["bad_steps"]
        print(f"Resuming from checkpoint step {global_step}")


def run_validation(step):
    unet.eval()
    vpipe = StableDiffusionPipeline(vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet,
                                    scheduler=DPMSolverMultistepScheduler.from_config(noise_scheduler.config),
                                    safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    vpipe.set_progress_bar_config(disable=True)
    imgs = []
    with torch.autocast("cuda", dtype=torch.float16):
        for cat in VALIDATION_CATEGORIES:
            g = torch.Generator(DEVICE).manual_seed(EVAL_SEEDS[0])
            imgs.append(vpipe(eval_prompts()[cat], negative_prompt=NEGATIVE_PROMPT, num_inference_steps=25,
                              guidance_scale=7.5, generator=g).images[0])
    out = RUN5_DIR / "validation"; out.mkdir(exist_ok=True)
    grid = image_grid(imgs, cols=len(imgs), labels=[f"step {step} {c}" for c in VALIDATION_CATEGORIES])
    grid.save(out / f"step_{step:05d}.png"); display(grid)
    del vpipe
    unet.train()


def save_checkpoint(step):
    # Write into a temporary folder, then rename: a runtime stop during the write
    # never leaves a half-written step_N folder that the resume code would trust.
    d, tmp = RUN5_DIR / f"step_{step}", RUN5_DIR / f".tmp_step_{step}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    save_lora(unet, tmp)
    torch.save({"optimizer": optimizer.state_dict(), "lr_scheduler": lr_sched.state_dict(),
                "scaler": scaler.state_dict(), "step": step, "loss_log": loss_log,
                "samples_drawn": sampler.drawn, "rng": rng_state(), "bad_steps": (n_skipped, n_overflow)}, tmp / "state.pt")
    shutil.rmtree(d, ignore_errors=True)
    tmp.rename(d)
    old = sorted(RUN5_DIR.glob("step_*"), key=lambda p: int(p.name.split("_")[1]))[:-KEEP_CHECKPOINTS]
    for o in old:
        shutil.rmtree(o, ignore_errors=True)

# %%
# Training loop
from tqdm.auto import tqdm


if STAGE5_DONE:
    global_step, MAX_LOOP = 0, 0      # nothing to train: the loop below does not run
else:
    data_iter = iter(loader)          # endless: see ResumableSampler
    pred_type = noise_scheduler.config.prediction_type
    unet.train()
    pbar = tqdm(total=MAX_TRAIN_STEPS, initial=global_step, desc="training")
    MAX_LOOP = MAX_TRAIN_STEPS
while global_step < MAX_LOOP:
    step_loss, skipped = 0.0, False
    for _ in range(GRAD_ACCUM):
        batch = next(data_iter)
        with torch.no_grad():
            pixels = batch["pixel_values"].to(DEVICE, torch.float16)
            latents = (vae.encode(pixels).latent_dist.sample() * vae.config.scaling_factor).float()
            enc = text_encoder(batch["input_ids"].to(DEVICE), return_dict=False)[0]
        noise = torch.randn_like(latents)
        if NOISE_OFFSET:
            noise += NOISE_OFFSET * torch.randn((latents.shape[0], latents.shape[1], 1, 1), device=DEVICE)
        t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=DEVICE).long()
        noisy = noise_scheduler.add_noise(latents, noise, t)
        target = noise if pred_type == "epsilon" else noise_scheduler.get_velocity(latents, noise, t)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = unet(noisy, t, enc, return_dict=False)[0]
        pred = pred.float()
        if SNR_GAMMA:
            snr = compute_snr(noise_scheduler, t)
            w = torch.clamp(snr, max=SNR_GAMMA) / (snr if pred_type == "epsilon" else snr + 1)
            loss = (F.mse_loss(pred, target, reduction="none").mean(dim=[1, 2, 3]) * w).mean()
        else:
            loss = F.mse_loss(pred, target)
        if not torch.isfinite(loss):
            skipped = True
            break
        scaler.scale(loss / GRAD_ACCUM).backward()
        step_loss += loss.item() / GRAD_ACCUM
    if skipped:
        optimizer.zero_grad(set_to_none=True)
        n_skipped += 1
        print(f"step {global_step}: non-finite loss, batch skipped")
        if n_skipped > 20:
            raise RuntimeError("Too many non-finite losses. Lower LEARNING_RATE or check the images.")
        continue
    if not optimizer_step(scaler, optimizer, lora_params):
        n_overflow += 1
        print(f"step {global_step}: fp16 overflow, the update was skipped (normal a few times at the start)")
        if n_overflow > 50:
            raise RuntimeError("Too many fp16 overflows. Lower LEARNING_RATE or check the images.")
        continue
    lr_sched.step()
    global_step += 1
    loss_log.append((global_step, step_loss, lr_sched.get_last_lr()[0]))
    pbar.update(1); pbar.set_postfix(loss=f"{step_loss:.4f}", lr=f"{lr_sched.get_last_lr()[0]:.2e}")
    if global_step % CHECKPOINT_EVERY == 0 or global_step == MAX_TRAIN_STEPS:
        save_checkpoint(global_step)
    if global_step % VALIDATE_EVERY == 0:
        run_validation(global_step)
if not STAGE5_DONE:
    pbar.close()

# %%
# Save the final fine-tuned LoRA with its provenance
if STAGE5_DONE:
    loss_log = read_csv_safe(FINETUNED_DIR / "loss_log.csv", ["step", "loss", "lr"]).astype(float).values.tolist()
    print("Stage 5 already done: the fine-tuned LoRA in", FINETUNED_DIR, "is kept as it is.")
else:
    keep_previous_lora(FINETUNED_DIR)
    save_lora(unet, FINETUNED_DIR)
    verify_original_copy()     # the preserved original must still be unchanged
    ds_counts = pd.Series([r["category"] for r in train_ds.rows]).value_counts().to_dict()
    train_record = {
        "parent_lora": {"repo": info["repo"], "revision": info["revision"], "sha256": info["sha256"]},
        "initialized_from": str(ORIGINAL_DIR / "pytorch_lora_weights.safetensors"),
        "resumed_from_checkpoint": str(init_file) if resume_from else None,
        "run": RUN5_DIR.name, "run_fingerprint": stage5_key,
        "base_model": BASE_MODEL, "base_revision": BASE_REVISION,
        "rank": info["rank"], "alpha": info["alpha"], "target_modules": info["target_modules"],
        "steps": global_step, "train_batch_size": TRAIN_BATCH_SIZE, "grad_accum": GRAD_ACCUM,
        "learning_rate": LEARNING_RATE, "lr_scheduler": LR_SCHEDULER, "warmup": LR_WARMUP_STEPS,
        "snr_gamma": SNR_GAMMA, "noise_offset": NOISE_OFFSET, "center_crop": CENTER_CROP,
        "random_flip": RANDOM_FLIP, "caption_dropout": CAPTION_DROPOUT, "resolution": RESOLUTION,
        "dataset_images": len(train_ds), "dataset_per_category": ds_counts,
        "weights_sha256": sha256_file(FINETUNED_DIR / "pytorch_lora_weights.safetensors"),
        "finished_utc": utc_now(),
    }
    pd.DataFrame(loss_log, columns=["step", "loss", "lr"]).to_csv(FINETUNED_DIR / "loss_log.csv", index=False)
    # written last: its presence (with the step count) is what marks Stage 5 as done
    (FINETUNED_DIR / "training_config.json").write_text(json.dumps(train_record, indent=2))
    finish_run(RUN5_DIR)
    print("Saved fine-tuned LoRA to", FINETUNED_DIR)

if loss_log:
    s, l, _ = zip(*loss_log)
    plt.figure(figsize=(8, 3)); plt.plot(s, l, alpha=0.3, label="loss")
    if len(l) >= 25:
        plt.plot(s[24:], np.convolve(l, np.ones(25) / 25, mode="valid"), label="moving average (25)")
    plt.xlabel("step"); plt.title("Continued training loss"); plt.legend(); plt.show()

free_gpu("unet", "vae", "text_encoder", "optimizer", "lr_sched", "scaler", "loader", "train_ds", "data_iter", "lora_params",
         "state", "batch", "pixels", "latents", "enc", "noise", "t", "noisy", "target", "pred", "snr", "w", "loss")

# Optional: upload to a PRIVATE Hugging Face repo (needs a write token). Off by default.
# from huggingface_hub import HfApi
# HfApi(token=HF_TOKEN).create_repo("your-username/nepali-dress-lora", private=True, exist_ok=True)
# HfApi(token=HF_TOKEN).upload_folder(folder_path=str(FINETUNED_DIR), repo_id="your-username/nepali-dress-lora")

# %% [markdown]
# ---
# ## Stage 6: evaluate the original vs the fine-tuned model
#
# Three models, same prompts, same seeds: **base** SD 1.5, **original** Nepal LoRA,
# **fine-tuned** (ours).
#
# Automatic proxy metrics (CLIP ViT-L/14):
# - `clip_score`: how well the image matches the prompt (0 to 100).
# - `category_correct`: CLIP puts the image in the requested dress category.
# - `ref_similarity`: similarity to the **real hold-out images** of the same category
#   (images that the model never saw). This is the closest automatic measure of "authentic".
#
# CLIP knows little about Nepali dresses, so these numbers are only a guide. The final decision
# comes from a **blind human review**: the notebook exports shuffled images without model names
# and a rating sheet.

# %%
full_pipeline_only("Stage 6")
if not lora_complete(FINETUNED_DIR):
    raise RuntimeError("Run Stage 5 first.")
verify_original_copy()
MODELS = {"base": None, "original": "original", "finetuned": "finetuned"}
STAGE6_DIR = EVAL_DIR / "stage6"

jobs = [{"model": model, "category": cat, "seed": seed, "prompt": prompt, "adapter": adapter,
         "path": str(STAGE6_DIR / model / f"{cat}_s{seed}.png")}
        for cat, prompt in eval_prompts().items() for seed in EVAL_SEEDS for model, adapter in MODELS.items()]
results = generate_or_reuse(jobs, adapters=[("original", ORIGINAL_DIR), ("finetuned", FINETUNED_DIR)])
rows = [{k: j[k] for k in ("model", "category", "seed", "prompt", "path")} | {"nsfw_flag": nsfw}
        for j, (_, nsfw) in zip(jobs, results)]
per_cat = len(EVAL_SEEDS) * len(MODELS)
for c_i, cat in enumerate(CATEGORIES):
    chunk = list(zip(jobs, results))[c_i * per_cat:(c_i + 1) * per_cat]
    print(cat)
    display(image_grid([img for _, (img, _) in chunk], cols=len(MODELS),
                       labels=[f"{j['model']} s{j['seed']}" for j, _ in chunk], cell=224))

# %%
judge = ClipJudge()
stage6 = clip_metrics(pd.DataFrame(rows), judge)

# similarity to the real hold-out images of the same category
stage6["ref_similarity"] = np.nan
for cat in CATEGORIES:
    refs = [Image.open(p) for p in sorted((HOLDOUT_DIR / cat).glob("*.jpg"))]
    if not refs:
        continue
    centroid = F.normalize(judge.image_emb(refs).mean(0, keepdim=True), dim=-1)
    idx = stage6.index[stage6["category"] == cat]
    gen = judge.image_emb([Image.open(p) for p in stage6.loc[idx, "path"]])
    stage6.loc[idx, "ref_similarity"] = (gen @ centroid.T).squeeze(-1).cpu().numpy()
free_gpu("judge")

stage6.to_csv(EVAL_DIR / "stage6_metrics.csv", index=False)
summary = stage6.groupby("model")[["clip_score", "category_correct", "p_true_category",
                                   "ref_similarity", "nsfw_flag"]].mean().reindex(list(MODELS)).round(3)
display(summary)
display(stage6.pivot_table(index="category", columns="model", values="ref_similarity").reindex(columns=list(MODELS)).round(3))
display(stage6.pivot_table(index="category", columns="model", values="category_correct").reindex(columns=list(MODELS)).round(2))

fig, axes = plt.subplots(1, 3, figsize=(13, 3))
for ax, col in zip(axes, ["clip_score", "category_correct", "ref_similarity"]):
    summary[col].plot.bar(ax=ax, color=["#9e9e9e", "#5b8def", "#e0703a"]); ax.set_title(col); ax.tick_params(axis="x", rotation=0)
plt.tight_layout(); plt.show()

# %%
# Blind human review: shuffled images without model names + rating sheet + separate key
FORCE_NEW_BLIND_REVIEW = False   # True = make a new shuffled set (this replaces the rating sheet!)
blind_dir = EVAL_DIR / "blind_review"
if ((blind_dir / "rating_sheet.csv").exists() and (EVAL_DIR / "blind_review_KEY.csv").exists()
        and not FORCE_NEW_BLIND_REVIEW):
    print(f"Blind review set already exists in {blind_dir}: kept as it is, so that ratings are never "
          f"overwritten. Set FORCE_NEW_BLIND_REVIEW = True to make a new one.")
else:
    shutil.rmtree(blind_dir, ignore_errors=True); blind_dir.mkdir(parents=True)
    order = stage6.sample(frac=1.0, random_state=7).reset_index(drop=True)
    sheet, key = [], []
    for i, r in order.iterrows():
        rid = f"r{i + 1:04d}.png"
        shutil.copy(r["path"], blind_dir / rid)
        sheet.append({"id": rid, "requested_dress": CATEGORIES[r["category"]]["label"],
                      "authentic_1_to_5": "", "garment_parts_correct_yes_no": "", "looks_generic_yes_no": "",
                      "notes": ""})
        key.append({"id": rid, "model": r["model"], "category": r["category"], "seed": r["seed"]})
    pd.DataFrame(key).to_csv(EVAL_DIR / "blind_review_KEY.csv", index=False)   # keep this away from the raters
    pd.DataFrame(sheet).to_csv(blind_dir / "rating_sheet.csv", index=False)    # written last = set complete
    print(f"Blind review: {len(sheet)} images in {blind_dir}. Give the folder and rating_sheet.csv to the "
          f"raters. Do not share blind_review_KEY.csv.")

# %%
# After the raters fill in rating_sheet.csv: join it with the key and compare the models
RATED_SHEET = blind_dir / "rating_sheet.csv"
rated = pd.read_csv(RATED_SHEET).merge(pd.read_csv(EVAL_DIR / "blind_review_KEY.csv"), on="id")
rated["authentic_1_to_5"] = pd.to_numeric(rated["authentic_1_to_5"], errors="coerce")
if rated["authentic_1_to_5"].notna().any():
    display(rated.groupby("model")["authentic_1_to_5"].agg(["mean", "count"]).reindex(list(MODELS)).round(2))
    display(rated.pivot_table(index="category", columns="model", values="authentic_1_to_5").reindex(columns=list(MODELS)).round(2))
else:
    print("No ratings yet. Fill in rating_sheet.csv, then run this cell again.")

(REPORT_DIR / "stage6_summary.json").write_text(json.dumps(
    {"automatic": summary.reset_index().to_dict(orient="records"),
     "finetuned_training": json.loads((FINETUNED_DIR / "training_config.json").read_text())}, indent=2, default=str))

# %% [markdown]
# ---
# ## Stage 7: retraining v2 (clean captions, portrait framing, text-encoder adapter)
#
# A test with 3 blind raters showed that v1 does not draw Haku Patasi from a normal prompt
# (`results/haku_patasi_test`). The causes and the fixes (`docs/retraining/2026-12-12-retraining-design.md`):
# - **Captions:** "a person in traditional Newar dress" hid who wears what. v2 captions name the
#   person (woman, man, couple, group) and each garment item, with the item name first.
#   The 135 "haku patasi" images were checked by eye; the trouser dance costume gets its own words.
# - **Framing:** Stage 5 cropped a 512x512 square from the middle of tall photos, so heads, feet
#   and the red hem were cut off. v2 trains each image in the size group nearest its shape.
# - **Text encoder:** v1 trained the UNet only, so the dress names never became words that the
#   model knows. v2 adds a new text-encoder adapter (it starts as a no-op).
# - **Lineage:** the v2 UNet adapter starts from the learned weights of v1 (all 256 tensors are
#   checked). v2 is saved to new folders; `original_lora/` and `finetuned_lora/` are not changed.
#   If you have no v1 of your own, Stage 7 starts from the released v1 (Quick start cell with `APP_ENGINE = "sd15"`).
#
# Long stages can also run as a background job on Colab:
# `python tools/run_cells.py nepali_dress_lora.py "# v2 helpers" "# Stage 7a" "# Stage 7b" "# Stage 7c" "# Stage 7d"`.

# %%
# Stage 7a: captions v2 (restart-safe: reused while its inputs do not change)
full_pipeline_only("Stage 7a")
CAPTIONS_V2_CSV = DATASET_DIR / "captions_v2.csv"
META_V2 = PROC_DIR / "metadata_v2.jsonl"
HAKU_REVIEW_CSV = DATASET_DIR / "haku_review.csv"   # by-eye labels of the "haku patasi" images
STAGE7A_STAMP = DATASET_DIR / "stage7a_done.json"
if not HAKU_REVIEW_CSV.exists():
    fetch_release_file("results/v2/haku_review.csv", HAKU_REVIEW_CSV)   # the labels of the Kaggle images
V2_EXCLUDE = set()   # processed files kept out of v2 (Commons rater references); none are in the dataset
CAPTION_V2_VERSION = "v2.1"

_cap_cols = ["file", "category", "raw", "auto_caption", "caption_edited"]
cap = read_csv_safe(CAPTIONS_CSV, _cap_cols)
if cap.empty:
    raise RuntimeError("No captions.csv rows: run Stage 4 first.")
item_tags = json.loads(ITEM_TAGS_JSON.read_text(encoding="utf-8")) if ITEM_TAGS_JSON.exists() else {}
review = dict(read_csv_safe(HAKU_REVIEW_CSV, ["file", "review"])[["file", "review"]].values)
key7a = hashlib.sha1(b"".join(p.read_bytes() for p in (CAPTIONS_CSV, ITEM_TAGS_JSON, HAKU_REVIEW_CSV) if p.exists())
                     + CAPTION_V2_VERSION.encode() + json.dumps(sorted(V2_EXCLUDE)).encode()).hexdigest()
STAGE7A_DONE = (STAGE7A_STAMP.exists() and META_V2.exists()
                and json.loads(STAGE7A_STAMP.read_text()).get("key") == key7a)


def blip_desc(auto_caption, items, category):
    """The BLIP part of a Stage 4 caption (the text after the prefix and the item list)."""
    if items:
        marker = ", ".join(items) + ", "
        return auto_caption.split(marker, 1)[-1]
    prefix = f"a photo of a {CATEGORIES[category]['phrase']}, "
    return auto_caption[len(prefix):] if auto_caption.startswith(prefix) else auto_caption.split(", ")[-1]


if STAGE7A_DONE:
    print(f"Stage 7a already done for these inputs: {META_V2} is reused.")
    v2_rows = [json.loads(l) for l in META_V2.read_text(encoding="utf-8").splitlines()]
else:
    v2_rows, table = [], []
    for _, r in cap.iterrows():
        if r["file"] in V2_EXCLUDE:
            continue
        items = item_tags.get(Path(r["raw"]).name) or []
        if "haku patasi" in items and r["file"] not in review:
            raise RuntimeError(f"{r['file']} has the 'haku patasi' label but no row in {HAKU_REVIEW_CSV}. Look at the "
                               f"image and add a row with its file name and one review word: wrap, drape, man, "
                               f"group, dance_trousers, dance_skirt or other.")
        desc = blip_desc(r["auto_caption"], items, r["category"])
        person = person_from_desc(desc)
        rv = review.get(r["file"]) or None
        text = str(r["caption_edited"]).strip() or caption_v2(r["category"], person, items, desc, rv,
                                                              CATEGORIES[r["category"]]["phrase"])
        with Image.open(PROC_DIR / r["file"]) as im:
            w, h = im.size
        group = "haku" if rv in ("wrap", "drape") else r["category"]
        v2_rows.append({"file_name": r["file"], "text": text, "category": r["category"],
                        "weight_group": group, "width": w, "height": h})
        table.append({"file": r["file"], "category": r["category"], "person": person, "review": rv or "",
                      "items": "; ".join(items), "caption_v2": text})
    from transformers import CLIPTokenizer
    _tok = CLIPTokenizer.from_pretrained(BASE_MODEL, subfolder="tokenizer", revision=BASE_REVISION)
    n_long = 0
    for t in table:
        ids = _tok(t["caption_v2"])["input_ids"]
        t["tokens"] = len(ids)
        n_long += len(ids) > 77
        if t["review"] in ("wrap", "drape") and "haku patasi" not in _tok.decode(ids[:77]):
            raise RuntimeError(f"'haku patasi' falls outside the 77 tokens: {t['caption_v2']}")
    pd.DataFrame(table).to_csv(CAPTIONS_V2_CSV, index=False)
    tmp = META_V2.with_suffix(".jsonl.part")
    tmp.write_text("".join(json.dumps(x) + "\n" for x in v2_rows), encoding="utf-8")
    os.replace(tmp, META_V2)
    tdf = pd.DataFrame(table)
    print(f"v2 captions: {len(tdf)} images; {n_long} longer than 77 tokens (the end is cut, the names are early)")
    print("person:", tdf.person.value_counts().to_dict())
    print("haku review:", tdf.review.replace("", "-").value_counts().to_dict())
    print("size groups:", pd.Series([str(bucket_for(x["width"], x["height"])) for x in v2_rows]).value_counts().to_dict())
    for t in tdf.sample(8, random_state=3).itertuples():
        print("  ", t.caption_v2)
    STAGE7A_STAMP.write_text(json.dumps({"key": key7a, "images": len(v2_rows), "finished_utc": utc_now()}))

# %%
# Stage 7b: v2 setup (models, adapters, data). Restart-safe: resumes from the last complete checkpoint.
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import (AutoencoderKL, DDPMScheduler, UNet2DConditionModel, StableDiffusionPipeline,
                       DPMSolverMultistepScheduler)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import compute_snr, cast_training_params
from diffusers.utils import convert_state_dict_to_diffusers

full_pipeline_only("Stage 7b")
# The V2_* environment variables only serve a short smoke test (for example V2_STEPS=6 into scratch folders).
V2_DIR = PROJECT_DIR / os.environ.get("V2_DIR_NAME", "finetuned_lora_v2")
CKPT_V2_DIR = PROJECT_DIR / os.environ.get("V2_CKPT_DIR_NAME", "checkpoints_v2")
V2_STEPS = int(os.environ.get("V2_STEPS", 1500))   # optimizer steps x grad accum 4 = 6000 image views (about 8 epochs)
V2_GRAD_ACCUM = 4
V2_LR_UNET, V2_LR_TE = 1e-4, 5e-5
V2_WARMUP = 100
V2_SNR_GAMMA = 5.0
V2_CAPTION_DROPOUT = 0.05
V2_CHECKPOINT_EVERY = int(os.environ.get("V2_CHECKPOINT_EVERY", 250))   # all kept (Test 1 compares 1000 and 1500)
V2_VALIDATE_EVERY = int(os.environ.get("V2_VALIDATE_EVERY", 250))
HAKU_SHARE = 0.20               # share of image views for the women's Haku Patasi images ("wrap", "drape")
TE_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj"]
V2_SEED = 42
FORCE_RETRAIN_V2 = False
HAKU_TEST_PROMPT = ("Generate a beautiful young Newari woman wearing traditional Haku Patasi, traditional "
                    "ornaments, and Newari hairstyle, standing against a simple white background.")
for d in (V2_DIR, CKPT_V2_DIR):
    d.mkdir(parents=True, exist_ok=True)

STAGE7_V1_DIR = first_complete_lora(FINETUNED_DIR, RELEASED_V1_DIR)     # your v1, else the released v1
if STAGE7_V1_DIR is None:
    raise RuntimeError('No complete v1 LoRA. Run Stage 5 first. To use the released v1, set APP_ENGINE = "sd15" in Setup 2, '
                       'then run Setup 2 and the Quick start cell.')
V1_FILE = STAGE7_V1_DIR / "pytorch_lora_weights.safetensors"
V1_SHA = sha256_file(V1_FILE)
STAGE7_SETTINGS = {k: globals()[k] for k in (
    "BASE_MODEL", "BASE_REVISION", "V2_STEPS", "V2_GRAD_ACCUM", "V2_LR_UNET", "V2_LR_TE", "V2_WARMUP", "V2_SNR_GAMMA",
    "V2_CAPTION_DROPOUT", "HAKU_SHARE", "TE_TARGETS", "V2_SEED", "BUCKETS")}
_cfg2 = V2_DIR / "training_config.json"
_done2 = json.loads(_cfg2.read_text()) if lora_complete(V2_DIR) else {}
STAGE7_DONE = not FORCE_RETRAIN_V2 and _done2.get("steps", 0) >= V2_STEPS
if STAGE7_DONE:
    print(f"Stage 7 is already done ({_done2['steps']} steps). Set FORCE_RETRAIN_V2 = True to train again.")
    if _done2["weights_sha256"] == RELEASE_SHA256["results/finetuned_lora_v2/pytorch_lora_weights.safetensors"]:
        print("Note: these weights are the released v2 LoRA of this project.")


if not META_V2.exists() and not STAGE7_DONE:
    raise RuntimeError("Run Stage 7a first.")
if not STAGE7_DONE or (_done2.get("run_fingerprint") and META_V2.exists()):
    stage7_key = run_fingerprint(training_files(META_V2), [V1_SHA], STAGE7_SETTINGS)
    if STAGE7_DONE and _done2["run_fingerprint"] != stage7_key:
        print("WARNING: the data, the v1 weights or the settings are not the same as in that run. "
              "Set FORCE_RETRAIN_V2 = True to train with the new ones.")
if not STAGE7_DONE:
    RUN7_DIR = open_run(CKPT_V2_DIR, stage7_key, STAGE7_SETTINGS, force=FORCE_RETRAIN_V2)
    print("Training run:", RUN7_DIR, "| v1 weights:", V1_FILE)
    if any(CKPT_V2_DIR.glob("step_*")):
        print(f"Note: the step_* folders directly in {CKPT_V2_DIR} are from an older notebook version. They are not used.")


def check_loaded(model, peft_sd):
    """Every tensor of peft_sd must now be in the model's 'default' adapter, unchanged."""
    params = dict(model.named_parameters())
    for k, v in peft_sd.items():
        pk = k.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight")
        if pk not in params or not torch.equal(params[pk].detach().float().cpu(), v.float().cpu()):
            raise RuntimeError(f"Adapter tensor not loaded exactly: {pk}")
    return len(peft_sd)


def save_lora_v2(out_dir):
    StableDiffusionPipeline.save_lora_weights(
        save_directory=str(out_dir),
        unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)),
        text_encoder_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(text_encoder)),
        safe_serialization=True)


class DressDatasetV2(Dataset):
    """Each image is resized to cover its size group (bucket_for) and center-cropped to it."""
    def __init__(self, rows):
        self.rows = rows
        self.tf = T.Compose([T.ToTensor(), T.Normalize([0.5], [0.5])])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(PROC_DIR / r["file_name"]).convert("RGB")
        bw, bh = bucket_for(*img.size)
        s = max(bw / img.width, bh / img.height)
        img = img.resize((max(bw, round(img.width * s)), max(bh, round(img.height * s))), Image.LANCZOS)
        left, top = (img.width - bw) // 2, (img.height - bh) // 2
        img = img.crop((left, top, left + bw, top + bh))
        text = "" if random.random() < V2_CAPTION_DROPOUT else r["text"]
        ids = tokenizer(text, max_length=tokenizer.model_max_length, padding="max_length",
                        truncation=True, return_tensors="pt").input_ids[0]
        return {"pixel_values": self.tf(img), "input_ids": ids}


if not STAGE7_DONE:
    random.seed(V2_SEED); np.random.seed(V2_SEED); torch.manual_seed(V2_SEED)
    info = load_stage1_info()
    verify_original_copy()
    tokenizer = CLIPTokenizer.from_pretrained(BASE_MODEL, subfolder="tokenizer", revision=BASE_REVISION)
    text_encoder = CLIPTextModel.from_pretrained(BASE_MODEL, subfolder="text_encoder", revision=BASE_REVISION,
                                                 torch_dtype=torch.float16).to(DEVICE)
    vae = AutoencoderKL.from_pretrained(BASE_MODEL, subfolder="vae", revision=BASE_REVISION,
                                        torch_dtype=torch.float16).to(DEVICE)
    unet = UNet2DConditionModel.from_pretrained(BASE_MODEL, subfolder="unet", revision=BASE_REVISION,
                                                torch_dtype=torch.float16).to(DEVICE)
    noise_scheduler = DDPMScheduler.from_pretrained(BASE_MODEL, subfolder="scheduler", revision=BASE_REVISION)
    freeze(text_encoder, vae, unet)
    unet.add_adapter(LoraConfig(r=info["rank"], lora_alpha=info["alpha"], init_lora_weights="gaussian",
                                target_modules=info["target_modules"]))
    text_encoder.add_adapter(LoraConfig(r=info["rank"], lora_alpha=info["alpha"], init_lora_weights="gaussian",
                                        target_modules=TE_TARGETS))      # gaussian A, zero B: starts as a no-op
    cast_training_params(unet, dtype=torch.float32)
    cast_training_params(text_encoder, dtype=torch.float32)

    resume_v2, state_v2 = last_checkpoint(RUN7_DIR), None
    if resume_v2:
        state_v2 = torch.load(resume_v2 / "state.pt", map_location="cpu", weights_only=False)
        set_peft_model_state_dict(unet, state_v2["unet_lora"])
        set_peft_model_state_dict(text_encoder, state_v2["te_lora"])
        n_u, n_t = check_loaded(unet, state_v2["unet_lora"]), check_loaded(text_encoder, state_v2["te_lora"])
        print(f"Resuming v2 from {resume_v2.name}: {n_u} UNet + {n_t} text-encoder tensors verified.")
    else:
        n_loaded = load_lora_into_unet(unet, V1_FILE)     # the lineage: the v2 UNet adapter starts from v1
        print(f"v2 UNet adapter initialized from v1 ({V1_FILE}, sha256 {V1_SHA[:12]}): {n_loaded} tensors verified.")
    unet_params = [p for p in unet.parameters() if p.requires_grad]
    te_params = [p for p in text_encoder.parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in unet_params + te_params)
    print(f"Trainable: UNet {sum(p.numel() for p in unet_params):,}, text encoder {sum(p.numel() for p in te_params):,}")
    unet.enable_gradient_checkpointing()
    # no checkpointing for the small text encoder: with a frozen base it can block the adapter gradients

    v2_rows = [json.loads(l) for l in META_V2.read_text(encoding="utf-8").splitlines()]
    train_ds_v2 = DressDatasetV2(v2_rows)
    from collections import Counter
    cat_n = Counter(r["category"] for r in v2_rows)
    w = np.array([cat_n[r["category"]] ** -0.5 for r in v2_rows])           # square-root balancing
    is_haku = np.array([r["weight_group"] == "haku" for r in v2_rows])
    if is_haku.any():
        w[is_haku] = HAKU_SHARE / (1 - HAKU_SHARE) * w[~is_haku].sum() / is_haku.sum()
    share = pd.Series(w, index=[r["weight_group"] for r in v2_rows]).groupby(level=0).sum() / w.sum()
    print("Share of image views per group:", share.round(3).to_dict())
    sampler = ResumableSampler(len(w), V2_SEED, w.tolist())
    loader_v2 = DataLoader(train_ds_v2, batch_size=1, sampler=sampler, num_workers=0, drop_last=True,
                           generator=torch.Generator())  # its own generator: a new iterator must not change the global one

    optimizer = torch.optim.AdamW([{"params": unet_params, "lr": V2_LR_UNET},
                                   {"params": te_params, "lr": V2_LR_TE}],
                                  betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8)
    lr_sched = get_scheduler("cosine", optimizer=optimizer, num_warmup_steps=V2_WARMUP, num_training_steps=V2_STEPS)
    scaler = torch.amp.GradScaler("cuda")
    global_step, loss_log, n_skipped, n_overflow = 0, [], 0, 0
    if state_v2:
        optimizer.load_state_dict(state_v2["optimizer"]); lr_sched.load_state_dict(state_v2["lr_scheduler"])
        scaler.load_state_dict(state_v2["scaler"]); global_step = state_v2["step"]; loss_log = state_v2["loss_log"]
        sampler.drawn = state_v2["samples_drawn"]; set_rng_state(state_v2["rng"])
        n_skipped, n_overflow = state_v2["bad_steps"]


def run_validation_v2(step):
    unet.eval(); text_encoder.eval()
    vpipe = StableDiffusionPipeline(vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet,
                                    scheduler=DPMSolverMultistepScheduler.from_config(noise_scheduler.config),
                                    safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    vpipe.set_progress_bar_config(disable=True)
    prompts = [("haku", HAKU_TEST_PROMPT, None), ("newar", eval_prompts()["newar"], "newar"),
               ("tharu", eval_prompts()["tharu"], "tharu"), ("daura", eval_prompts()["daura_suruwal"], "daura_suruwal")]
    imgs = []
    with torch.autocast("cuda", dtype=torch.float16):
        for _, p, c in prompts:
            g = torch.Generator(DEVICE).manual_seed(EVAL_SEEDS[0])
            imgs.append(vpipe(p, negative_prompt=negative_for(c), num_inference_steps=30, guidance_scale=9.0,
                              height=768, width=512, generator=g).images[0])
    out = RUN7_DIR / "validation"; out.mkdir(exist_ok=True)
    image_grid(imgs, cols=len(imgs), labels=[f"step {step} {n}" for n, _, _ in prompts]).save(out / f"step_{step:05d}.png")
    del vpipe
    unet.train(); text_encoder.train()


def save_checkpoint_v2(step):
    d, tmp = RUN7_DIR / f"step_{step}", RUN7_DIR / f".tmp_step_{step}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    save_lora_v2(tmp)                                   # diffusers file, for evaluation of this checkpoint
    torch.save({"unet_lora": get_peft_model_state_dict(unet), "te_lora": get_peft_model_state_dict(text_encoder),
                "optimizer": optimizer.state_dict(), "lr_scheduler": lr_sched.state_dict(),
                "scaler": scaler.state_dict(), "step": step, "loss_log": loss_log,
                "samples_drawn": sampler.drawn, "rng": rng_state(), "bad_steps": (n_skipped, n_overflow)}, tmp / "state.pt")
    shutil.rmtree(d, ignore_errors=True)
    tmp.rename(d)

# %%
# Stage 7c: v2 training loop
from tqdm.auto import tqdm

if STAGE7_DONE:
    global_step, V2_LOOP = 0, 0     # nothing to train: the loop below does not run
else:
    data_iter_v2 = iter(loader_v2)          # endless: see ResumableSampler
    pred_type = noise_scheduler.config.prediction_type
    unet.train(); text_encoder.train()
    pbar = tqdm(total=V2_STEPS, initial=global_step, desc="training v2", mininterval=30)
    V2_LOOP = V2_STEPS
while global_step < V2_LOOP:
    step_loss, skipped = 0.0, False
    for _ in range(V2_GRAD_ACCUM):
        batch = next(data_iter_v2)
        with torch.no_grad():
            pixels = batch["pixel_values"].to(DEVICE, torch.float16)
            latents = (vae.encode(pixels).latent_dist.sample() * vae.config.scaling_factor).float()
        noise = torch.randn_like(latents)
        t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=DEVICE).long()
        noisy = noise_scheduler.add_noise(latents, noise, t)
        target = noise if pred_type == "epsilon" else noise_scheduler.get_velocity(latents, noise, t)
        with torch.autocast("cuda", dtype=torch.float16):
            enc = text_encoder(batch["input_ids"].to(DEVICE), return_dict=False)[0]   # trains the text adapter
            pred = unet(noisy, t, enc, return_dict=False)[0]
        pred = pred.float()
        snr = compute_snr(noise_scheduler, t)
        wgt = torch.clamp(snr, max=V2_SNR_GAMMA) / (snr if pred_type == "epsilon" else snr + 1)
        loss = (F.mse_loss(pred, target, reduction="none").mean(dim=[1, 2, 3]) * wgt).mean()
        if not torch.isfinite(loss):
            skipped = True
            break
        scaler.scale(loss / V2_GRAD_ACCUM).backward()
        step_loss += loss.item() / V2_GRAD_ACCUM
    if skipped:
        optimizer.zero_grad(set_to_none=True)
        n_skipped += 1
        print(f"step {global_step}: non-finite loss, batch skipped")
        if n_skipped > 20:
            raise RuntimeError("Too many non-finite losses. Lower the learning rates or check the images.")
        continue
    if not optimizer_step(scaler, optimizer, unet_params + te_params):
        n_overflow += 1
        print(f"step {global_step}: fp16 overflow, the update was skipped (normal a few times at the start)")
        if n_overflow > 50:
            raise RuntimeError("Too many fp16 overflows. Lower the learning rates or check the images.")
        continue
    lr_sched.step()
    global_step += 1
    loss_log.append((global_step, step_loss, lr_sched.get_last_lr()[0]))
    pbar.update(1)
    if global_step % 50 == 0:
        print(f"step {global_step}: loss {np.mean([x[1] for x in loss_log[-50:]]):.4f}", flush=True)
    if global_step % V2_CHECKPOINT_EVERY == 0 or global_step == V2_STEPS:
        save_checkpoint_v2(global_step)
    if global_step % V2_VALIDATE_EVERY == 0:
        run_validation_v2(global_step)
if not STAGE7_DONE:
    pbar.close()

# %%
# Stage 7d: v2 save with provenance
if STAGE7_DONE:
    print("Stage 7 already done: the v2 LoRA in", V2_DIR, "is kept as it is.")
else:
    keep_previous_lora(V2_DIR)
    save_lora_v2(V2_DIR)
    verify_original_copy()
    if sha256_file(V1_FILE) != V1_SHA:
        raise RuntimeError("The v1 LoRA file changed during Stage 7. It must stay unchanged.")
    pd.DataFrame(loss_log, columns=["step", "loss", "lr"]).to_csv(V2_DIR / "loss_log.csv", index=False)
    record = {
        "version": "v2", "initialized_from": str(V1_FILE), "initialized_from_sha256": V1_SHA,
        "run": RUN7_DIR.name, "run_fingerprint": stage7_key,
        "unet_adapter": {"rank": info["rank"], "alpha": info["alpha"], "target_modules": info["target_modules"],
                         "learning_rate": V2_LR_UNET},
        "text_encoder_adapter": {"rank": info["rank"], "alpha": info["alpha"], "target_modules": TE_TARGETS,
                                 "learning_rate": V2_LR_TE, "initialized": "new (lora_B = 0)"},
        "base_model": BASE_MODEL, "base_revision": BASE_REVISION, "steps": global_step,
        "grad_accum": V2_GRAD_ACCUM, "warmup": V2_WARMUP, "lr_scheduler": "cosine", "snr_gamma": V2_SNR_GAMMA,
        "caption_dropout": V2_CAPTION_DROPOUT, "random_flip": False, "size_groups": BUCKETS,
        "haku_share": HAKU_SHARE, "captions": str(META_V2), "caption_version": CAPTION_V2_VERSION,
        "dataset_images": len(train_ds_v2),
        "dataset_per_category": pd.Series([r["category"] for r in v2_rows]).value_counts().to_dict(),
        "weights_sha256": sha256_file(V2_DIR / "pytorch_lora_weights.safetensors"), "finished_utc": utc_now(),
    }
    (V2_DIR / "training_config.json").write_text(json.dumps(record, indent=2))   # written last: marks Stage 7 done
    finish_run(RUN7_DIR)
    print("Saved v2 LoRA to", V2_DIR)
    free_gpu("unet", "vae", "text_encoder", "optimizer", "lr_sched", "scaler", "loader_v2", "train_ds_v2", "data_iter_v2",
             "unet_params", "te_params", "state_v2", "batch", "pixels", "latents", "enc", "noise", "t", "noisy", "target",
             "pred", "snr", "wgt", "loss")

# %% [markdown]
# ---
# ## Done
#
# To use the LoRAs that you trained, set `APP_ENGINE = "sd15"` in Setup 2 and run Setup 2 again. Then go
# back to the app cell (Stage 8, after the Quick start) and run it again.
