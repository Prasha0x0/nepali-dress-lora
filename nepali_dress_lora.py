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
# **Quick start (about 5 minutes):** select **Runtime > Run all**. The notebook installs what is
# missing, downloads the trained LoRAs of this project and starts the app. Open the `gradio.live`
# link that the app cell shows. "Run all" stops at the app cell, so it never starts the training.
# The quick start does not use Google Drive.
#
# **Full pipeline (several hours of GPU time):** in Setup 2, set `USE_DRIVE = True`, so that all
# outputs go to `MyDrive/nepali_dress_lora/` and you can continue after a disconnect. Run the setup
# cells, then one stage at a time (Stages 1 to 7). Each stage reads what it needs from Drive, so you
# can restart the runtime between stages. Then run the app cell again to use your own LoRAs.
#
# **Important finding (Stage 1):** the existing Nepal LoRA (`sushan98/nepal-lora-test`) is a
# **Stable Diffusion 1.5** LoRA. The previous version of this notebook loaded **SDXL**. An SD 1.5
# LoRA cannot be loaded into SDXL, and its weights cannot initialize an SDXL adapter. To keep
# the learned weights, this notebook uses the SD 1.5 base model that the LoRA was trained on.

# %% [markdown]
# ## Setup 1: install packages
#
# Colab already has most packages. This cell installs only the ones that are missing or too old,
# so it does not upgrade (and break) the packages of Colab.

# %%
# %pip install -q "diffusers>=0.32" "transformers>=4.46" "accelerate>=0.34" "peft>=0.13" "safetensors>=0.4" sentencepiece "gradio>=4.44" imagehash pillow-heif

# %% [markdown]
# ## Setup 2: configuration, storage and shared helpers
#
# Run this cell after every runtime restart. Change the values in the CONFIG block only.

# %%
import os, re, gc, csv, json, math, shutil, random, hashlib, zipfile, datetime, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, ImageDraw
from IPython.display import display

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================== CONFIG ==============================
# Storage. False (quick start): files go to /content/nepali_dress_lora and are lost when the runtime
# stops. True (full pipeline): files go to Google Drive, MyDrive/nepali_dress_lora, and Colab asks
# for access to your Drive.
USE_DRIVE = False
ALLOW_CPU = False         # True: continue without a GPU (one image then takes several minutes)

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
                  "sari wrap and patuka waist sash"},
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
EVAL_TEMPLATE = "a full-body photo of a {phrase}, standing outdoors in Kathmandu, natural light, high detail"
# ====================================================================

# ---- storage: Google Drive (USE_DRIVE) or /content on Colab, a local folder elsewhere
try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
if IN_COLAB and USE_DRIVE:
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
           "If Colab gives you no GPU now, try again later, or set ALLOW_CPU = True (very slow).")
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
                   negative_prompt=NEGATIVE_PROMPT, height=RESOLUTION, width=RESOLUTION, extra_adapters=()):
    """adapter=None means the base model without any LoRA. extra_adapters: (name, weight) pairs that are
    active as well, for example the Hyper-SD speed LoRA of the app. Returns (image, nsfw_flag)."""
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
    out = pipe(prompt, negative_prompt=negative_prompt, num_inference_steps=int(steps),
               guidance_scale=float(guidance), height=int(height), width=int(width), generator=g)
    nsfw = bool(out.nsfw_content_detected[0]) if getattr(out, "nsfw_content_detected", None) else False
    return out.images[0], nsfw


def generate_or_reuse(jobs, adapters):
    """Restart-safe generation. jobs: dicts with prompt, seed, adapter, path.
    An image that is already on Drive is reused; only missing images are generated (the
    pipeline is loaded only if something is missing). Each image is saved at once, so a
    runtime stop loses at most the image in progress."""
    pipe, results, made = None, [], 0
    for j in jobs:
        p = Path(j["path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        flags_file = p.parent / "nsfw.json"
        flags = json.loads(flags_file.read_text()) if flags_file.exists() else {}
        if p.exists():
            img, nsfw = Image.open(p).convert("RGB"), bool(flags.get(p.name, False))
        else:
            if pipe is None:
                pipe = load_pipeline(adapters)
            img, nsfw = generate_image(pipe, j["prompt"], j["seed"], adapter=j["adapter"])
            tmp = p.with_name(p.stem + ".part.png")
            img.save(tmp)
            os.replace(tmp, p)                       # atomic: never a half-written image
            flags[p.name] = nsfw
            flags_file.write_text(json.dumps(flags))
            made += 1
        results.append((img, nsfw))
    if pipe is not None:
        del pipe
        free_gpu()
    print(f"Images: {len(jobs) - made} reused from Drive, {made} generated.")
    return results


# ---- CLIP judge: automatic proxy metrics (Stage 4 label check, Stages 2 and 6 metrics)
class ClipJudge:
    def __init__(self, name="openai/clip-vit-large-patch14"):
        from transformers import CLIPModel, CLIPProcessor
        self.model = CLIPModel.from_pretrained(name, torch_dtype=torch.float16).to(DEVICE).eval()
        self.proc = CLIPProcessor.from_pretrained(name)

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
import math as _math
import re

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
    """Tuned negative prompt (Haku Patasi test) with gender words that fit the dress."""
    if category in WOMENS_DRESSES:
        return "man, male, boy, cap, hat, " + TUNED_NEG
    if category in MENS_DRESSES:
        return "woman, female, " + TUNED_NEG
    return TUNED_NEG


# Nepali dress names -> English, applied before NLLB (NLLB turned "हाकु पतासी" into "Haku Dotasi")
DRESS_GLOSSARY = {"हाकु पतासी": "haku patasi", "हाकु पतासि": "haku patasi", "हाकुपतासी": "haku patasi",
                  "दौरा सुरुवाल": "daura suruwal", "दौरा-सुरुवाल": "daura suruwal", "ढाका टोपी": "dhaka topi",
                  "गुन्यू चोलो": "gunyu cholo", "गुन्यु चोलो": "gunyu cholo", "चौबन्दी चोलो": "chaubandi cholo",
                  "न्यापु सिखः": "nyapu shikha", "तपालन": "tapalan"}


def protect_dress_names(text):
    for np_name, en in DRESS_GLOSSARY.items():
        text = text.replace(np_name, en)
    return text


# Dress names in an English prompt -> dress category. The first match in this order wins
# (Daura Suruwal before Dhaka topi, because a Daura Suruwal outfit includes the cap).
DRESS_KEYWORDS = [
    ("newar", r"haku\s*pat[a]?si|haku\s*parsi|jyapu|newar[i]?\s+(dress|attire|costume|outfit|sari)"),
    ("daura_suruwal", r"daura|suruwal|labeda"),
    ("sari_cholo", r"dhaka\s+cholo|dhaka\s+blouse|sari\s+with\s+(a\s+)?dhaka"),
    ("dhaka_topi", r"dhaka\s+topi|dhaka\s+cap|\btopi\b"),
    ("gunyu_cholo", r"gun[yi][ou]"),
    ("chaubandi_cholo", r"chaubandi"),
    ("gurung", r"gurung|ghalek|makhamali"),
    ("sherpa", r"sherpa|\bchuba\b|pangden"),
    ("tharu", r"\btharu\b"),
    ("limbu", r"limbu|mekhli"),
]


def detect_category(text):
    """The dress category named in an English prompt, or None (used when no category is chosen)."""
    t = str(text or "").lower()
    return next((cat for cat, pat in DRESS_KEYWORDS if re.search(pat, t)), None)


# %% [markdown]
# ## Quick start: use the trained LoRAs (no training)
#
# **Runtime > Run all** runs this cell and the app cell below it. The next cell downloads the
# original Nepal LoRA (Hugging Face) and the trained v1 and v2 LoRAs of this project (GitHub), and
# checks their SHA-256. It does not replace LoRAs that you trained yourself. To train everything
# yourself, skip this cell and the app cell, and run Stages 1 to 7 first.

# %%
# Quick start: download the trained LoRAs of this project
import urllib.request

GITHUB_REPO, GITHUB_BRANCH = "Prasha0x0/nepali-dress-lora", "main"
RELEASES = {FINETUNED_DIR: ("results/finetuned_lora", ["training_config.json", "pytorch_lora_weights.safetensors"]),
            PROJECT_DIR / "finetuned_lora_v2": ("results/finetuned_lora_v2",
                                                ["training_config.json", "ship.json",
                                                 "pytorch_lora_weights.safetensors"])}


def release_ok(folder):
    cfg, weights = folder / "training_config.json", folder / "pytorch_lora_weights.safetensors"
    return (cfg.exists() and weights.exists()
            and sha256_file(weights) == json.loads(cfg.read_text())["weights_sha256"])


ensure_original_copy()
for folder, (src, names) in RELEASES.items():
    if release_ok(folder):
        print(f"Found a complete LoRA in {folder}: kept as it is.")
        continue
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        url = f"https://raw.githubusercontent.com/{GITHUB_REPO}/{GITHUB_BRANCH}/{src}/{name}"
        tmp = folder / f".{name}.part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, folder / name)
    if not release_ok(folder):
        raise RuntimeError(f"The download to {folder} does not match its SHA-256. Run this cell again.")
    print(f"Downloaded and verified {folder}")
print("Quick start ready. Now run the next cell (the app).")

# %% [markdown]
# ---
# ## Stage 8: Gradio application (the app)
#
# This cell starts the app and keeps running. Open the `gradio.live` link that it shows (or use the
# app below the cell). The first start downloads SD 1.5 (2.7 GB); the Nepali translator (2.5 GB)
# loads in the background, so English prompts work at once. To stop the app, stop this cell.
#
# - Prompt in Nepali or English (Nepali is translated to English with NLLB-200, because the
#   SD 1.5 text encoder only understands English). Dress names are kept by a small glossary.
# - Choose the model: base, original Nepal LoRA, our fine-tuned v1, or v2 (Stage 7).
# - Optional dress category: adds the exact dress description to the prompt, and sets the
#   negative prompt for that dress.
# - Mode: **Fast** (default) adds the Hyper-SD 8-step LoRA: 8 steps, guidance 5, about 2.5 s per image
#   on a T4. **Standard** is the tested v2 setting: 30 steps, guidance 9, about 7 to 8.5 s per image.
# - Defaults from the tests: portrait 512x768; the v2 default model and strength come from
#   `finetuned_lora_v2/ship.json`, written after the blind-rater tests.
# - **Compare** generates the same prompt and seed with all models side by side.

# %%
import gradio as gr
import threading
# Import the translator classes here, in the main thread: imports inside a background thread can
# deadlock with the imports of the SD 1.5 load (Python 3.13 _DeadlockError).
from transformers import AutoTokenizer, M2M100ForConditionalGeneration

NLLB_DEVICE = "cuda" if DEVICE == "cuda" else "cpu"   # on a TPU, text generation recompiles per prompt
nllb_name = "facebook/nllb-200-distilled-600M"
# The main branch has only pytorch_model.bin, and transformers then also downloads Hugging Face's
# safetensors conversion (PR 45, by SFconvertbot): 2 x 2.5 GB. Load that pinned conversion only.
NLLB_REVISION = "a3e77be725cf30383f1faeb8d2f0b0ea98ac554e"
nllb_ready, nllb_error = threading.Event(), []


def load_nllb():
    """Load the translator model in the background, so the app starts while it downloads (2.5 GB)."""
    global nllb
    try:
        nllb = M2M100ForConditionalGeneration.from_pretrained(
            nllb_name, revision=NLLB_REVISION, use_safetensors=True,
            torch_dtype=torch.float16 if NLLB_DEVICE == "cuda" else torch.float32).to(NLLB_DEVICE).eval()
    except Exception as e:
        nllb_error.append(e)
    finally:
        nllb_ready.set()


def to_english(text):
    names = [en for np_name, en in DRESS_GLOSSARY.items() if np_name in text]
    text = protect_dress_names(text)
    if not SOURCE_LANG or not re.search(r"[ऀ-ॿ]", text):
        return text                      # no Devanagari -> already English
    if not nllb_ready.wait(timeout=600):
        raise gr.Error("The Nepali translator is still loading. Try again in a minute.")
    if nllb_error:
        raise gr.Error(f"The Nepali translator did not load: {nllb_error[0]}")
    inp = nllb_tok(text, return_tensors="pt", truncation=True).to(NLLB_DEVICE)
    with torch.no_grad():
        out = nllb.generate(**inp, max_length=200,
                            forced_bos_token_id=nllb_tok.convert_tokens_to_ids("eng_Latn"))
    en_text = nllb_tok.batch_decode(out, skip_special_tokens=True)[0]
    missing = [n for n in dict.fromkeys(names) if n.lower() not in en_text.lower()]
    return en_text + "".join(f", {n}" for n in missing)   # never lose a dress name in translation


V2_DIR = PROJECT_DIR / "finetuned_lora_v2"
v2_ship = json.loads((V2_DIR / "ship.json").read_text()) if (V2_DIR / "ship.json").exists() else {}
app_adapters = [("original", ORIGINAL_DIR)]
if (FINETUNED_DIR / "pytorch_lora_weights.safetensors").exists():
    app_adapters.append(("finetuned", FINETUNED_DIR))
if (V2_DIR / "pytorch_lora_weights.safetensors").exists():
    app_adapters.append(("finetuned_v2", V2_DIR))
app_pipe = load_pipeline(adapters=app_adapters)

# Fast mode: the Hyper-SD 8-step LoRA (ByteDance) makes an image in 8 steps instead of 30 (about 3 times
# faster). In the blind test of 13 December 2026 it also scored higher (results/benchmarks_2026-12-13/).
from diffusers import DDIMScheduler
from huggingface_hub import hf_hub_download
HYPER_REPO, HYPER_FILE = "ByteDance/Hyper-SD", "Hyper-SD15-8steps-CFG-lora.safetensors"
HYPER_REVISION = "bc08d970a87c74c71209491d64e3525845698863"
app_pipe.load_lora_weights(hf_hub_download(HYPER_REPO, HYPER_FILE, revision=HYPER_REVISION),
                           adapter_name="hyper8")
SCHEDULERS = {"standard": app_pipe.scheduler,
              "fast": DDIMScheduler.from_config(app_pipe.scheduler.config, timestep_spacing="trailing")}
MODES = {"Fast (8 steps)": ("fast", 8, 5.0), "Standard (30 steps)": ("standard", 30, 9.0)}  # kind, steps, guidance
DEFAULT_MODE = "Fast (8 steps)"

# Start the translator load only now, after the model loads above: their imports must not run at the
# same time as the imports of the background thread.
if SOURCE_LANG:
    nllb_tok = AutoTokenizer.from_pretrained(nllb_name, revision=NLLB_REVISION, src_lang=SOURCE_LANG)  # 22 MB
    threading.Thread(target=load_nllb, daemon=True).start()

MODEL_CHOICES = {"Base SD 1.5 (no LoRA)": None, "Original Nepal LoRA": "original"}
if any(n == "finetuned" for n, _ in app_adapters):
    MODEL_CHOICES["Fine-tuned v1 (ours)"] = "finetuned"
if any(n == "finetuned_v2" for n, _ in app_adapters):
    MODEL_CHOICES["Fine-tuned v2 (ours)"] = "finetuned_v2"
DEFAULT_MODEL = ("Fine-tuned v2 (ours)" if v2_ship.get("default") and "Fine-tuned v2 (ours)" in MODEL_CHOICES
                 else "Fine-tuned v1 (ours)" if "Fine-tuned v1 (ours)" in MODEL_CHOICES else list(MODEL_CHOICES)[-1])
DEFAULT_STRENGTH = float(v2_ship.get("strength", 1.0)) if DEFAULT_MODEL == "Fine-tuned v2 (ours)" else 1.0
SIZES = {"Portrait 512x768": (512, 768), "Square 512x512": (512, 512)}
CATEGORY_CHOICES = ["(none)"] + [v["label"] for v in CATEGORIES.values()]
LABEL_TO_CAT = {v["label"]: k for k, v in CATEGORIES.items()}
print("Models:", MODEL_CHOICES, "| default:", DEFAULT_MODEL, "strength", DEFAULT_STRENGTH)


def negative_for_label(category_label):
    return negative_for(LABEL_TO_CAT.get(category_label))


def build_prompt(user_prompt, category_label, negative):
    """Returns (English prompt, negative prompt, note). With no category chosen, a dress named in the
    prompt (detect_category) selects the category; its negative prompt is used if the box was not edited."""
    if not user_prompt or not user_prompt.strip():
        raise gr.Error("Please enter a prompt.")
    prompt_en = to_english(user_prompt.strip())
    cat = LABEL_TO_CAT.get(category_label)
    auto = cat is None and detect_category(prompt_en) is not None
    if auto:
        cat = detect_category(prompt_en)
    if cat:
        prompt_en = f"a photo of a {CATEGORIES[cat]['phrase']}, {prompt_en}"
    negative = negative or ""
    if auto and negative.strip() == negative_for(None).strip():
        negative = negative_for(cat)
    note = f"[dress found in the prompt: {CATEGORIES[cat]['label']}] " if auto else ""
    return prompt_en, negative, note


def pick_seed(seed):
    seed = -1 if seed is None else int(seed)       # an empty seed box means random
    return int(torch.randint(0, 2**31, (1,)).item()) if seed < 0 else seed


def use_mode(mode):
    """Set the scheduler of the mode. Returns the extra adapters: the Hyper-SD LoRA in Fast mode."""
    kind = MODES.get(mode, MODES[DEFAULT_MODE])[0]
    app_pipe.scheduler = SCHEDULERS[kind]
    return [("hyper8", 1.0)] if kind == "fast" else []


def mode_defaults(mode):
    _, steps, guidance = MODES[mode]
    return steps, guidance


def app_generate(user_prompt, category_label, model_label, strength, steps, guidance, seed, negative, size,
                 mode=DEFAULT_MODE):
    (prompt_en, negative, note), seed = build_prompt(user_prompt, category_label, negative), pick_seed(seed)
    w, h = SIZES[size]
    img, nsfw = generate_image(app_pipe, prompt_en, seed, adapter=MODEL_CHOICES[model_label],
                               scale=float(strength), steps=steps, guidance=guidance, negative_prompt=negative,
                               height=h, width=w, extra_adapters=use_mode(mode))
    if nsfw:
        gr.Warning("The safety checker blocked this image. Try another seed.")
    return img, note + prompt_en, seed


def app_compare(user_prompt, category_label, model_label, strength, steps, guidance, seed, negative, size,
                mode=DEFAULT_MODE):
    (prompt_en, negative, note), seed = build_prompt(user_prompt, category_label, negative), pick_seed(seed)
    w, h = SIZES[size]
    extra, gallery = use_mode(mode), []
    for label, adapter in MODEL_CHOICES.items():
        img, _ = generate_image(app_pipe, prompt_en, seed, adapter=adapter, scale=float(strength),
                                steps=steps, guidance=guidance, negative_prompt=negative, height=h, width=w,
                                extra_adapters=extra)
        gallery.append((img, label))
    return gallery, note + prompt_en, seed


with gr.Blocks(title="Nepali Traditional Dress Generator") as demo:
    gr.Markdown("## Nepali Traditional Dress Generator\n"
                "Type a description in Nepali or English. Choose a dress category for the most "
                "authentic result. With no category, the app looks for a dress name in your prompt "
                "(for example Haku Patasi or Daura Suruwal) and uses that dress.")
    with gr.Row():
        with gr.Column():
            prompt_in = gr.Textbox(label="Prompt", lines=3,
                                   placeholder="e.g. a woman at a festival in Bhaktapur, smiling")
            category_in = gr.Dropdown(CATEGORY_CHOICES, value="(none)", label="Dress category")
            model_in = gr.Dropdown(list(MODEL_CHOICES), value=DEFAULT_MODEL, label="Model")
            strength_in = gr.Slider(0.0, 1.5, value=DEFAULT_STRENGTH, step=0.05, label="LoRA strength")
            size_in = gr.Radio(list(SIZES), value="Portrait 512x768", label="Image size")
            mode_in = gr.Radio(list(MODES), value=DEFAULT_MODE, label="Mode (Fast: Hyper-SD, 8 steps)")
            steps_in = gr.Slider(4, 50, value=MODES[DEFAULT_MODE][1], step=1, label="Steps")
            guid_in = gr.Slider(1, 12, value=MODES[DEFAULT_MODE][2], step=0.5, label="Guidance")
            seed_in = gr.Number(value=-1, label="Seed (-1 = random)")
            neg_in = gr.Textbox(value=negative_for(None), label="Negative prompt (set by the dress category)",
                                lines=3)
            with gr.Row():
                gen_btn = gr.Button("Generate", variant="primary")
                cmp_btn = gr.Button("Compare all models")
        with gr.Column():
            out_img = gr.Image(label="Generated image")
            out_gallery = gr.Gallery(label="Comparison (same prompt and seed)", columns=4)
            out_prompt = gr.Textbox(label="English prompt sent to the model")
            out_seed = gr.Number(label="Seed used")
    category_in.change(negative_for_label, category_in, neg_in)
    mode_in.change(mode_defaults, mode_in, [steps_in, guid_in])
    inputs = [prompt_in, category_in, model_in, strength_in, steps_in, guid_in, seed_in, neg_in, size_in, mode_in]
    # one queue for both buttons: they share one pipeline and its adapter state
    gen_btn.click(app_generate, inputs, [out_img, out_prompt, out_seed], concurrency_id="gpu")
    cmp_btn.click(app_compare, inputs, [out_gallery, out_prompt, out_seed], concurrency_id="gpu")

demo.launch(share=True, debug=True)

# %% [markdown]
# ---
# ## Stage 1: download and inspect the existing Nepal LoRA
#
# **The full pipeline starts here.** "Run all" stops at the app cell above, so the stages below run
# only when you run them. Set `USE_DRIVE = True` in Setup 2 first, so that your work is kept.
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
flagged = []
if STAGE4_DONE:   # the CLIP results were saved in clean_report.csv by the complete run
    flagged = [k for k in kept if k.get("clip_pred") and k["clip_pred"] != k["category"]
               and float(k.get("clip_p_own") or 0) < 0.4]
else:
    judge = ClipJudge()
    for i in range(0, len(kept), 32):
        chunk = kept[i:i + 32]
        cats, probs = judge.category_probs([Image.open(k["path"]).convert("RGB") for k in chunk])
        for k, pr in zip(chunk, probs):
            pred = cats[int(pr.argmax())]
            k["clip_pred"], k["clip_p_own"] = pred, float(pr[cats.index(k["category"])])
            if pred != k["category"] and float(pr.max()) > 0.6:
                flagged.append(k)
    free_gpu("judge")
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
    blip_proc = BlipProcessor.from_pretrained(blip_name)
    blip = BlipForConditionalGeneration.from_pretrained(blip_name, torch_dtype=torch.float16).to(DEVICE).eval()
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
#    disconnects, run this stage again: it continues from the last checkpoint.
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
_cfg = FINETUNED_DIR / "training_config.json"
STAGE5_DONE = (not FORCE_RETRAIN and (FINETUNED_DIR / "pytorch_lora_weights.safetensors").exists()
               and _cfg.exists() and json.loads(_cfg.read_text()).get("steps", 0) >= MAX_TRAIN_STEPS)
if STAGE5_DONE:
    print(f"Stage 5 is already done ({json.loads(_cfg.read_text())['steps']} steps, finished "
          f"{json.loads(_cfg.read_text()).get('finished_utc')}). Skipping all Stage 5 cells. "
          f"Set FORCE_RETRAIN = True to train again.")

if not STAGE5_DONE:
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    tokenizer = CLIPTokenizer.from_pretrained(BASE_MODEL, subfolder="tokenizer", revision=BASE_REVISION)
    text_encoder = CLIPTextModel.from_pretrained(BASE_MODEL, subfolder="text_encoder", revision=BASE_REVISION,
                                                 torch_dtype=torch.float16).to(DEVICE)
    vae = AutoencoderKL.from_pretrained(BASE_MODEL, subfolder="vae", revision=BASE_REVISION,
                                        torch_dtype=torch.float16).to(DEVICE)
    unet = UNet2DConditionModel.from_pretrained(BASE_MODEL, subfolder="unet", revision=BASE_REVISION,
                                                torch_dtype=torch.float16).to(DEVICE)
    noise_scheduler = DDPMScheduler.from_pretrained(BASE_MODEL, subfolder="scheduler", revision=BASE_REVISION)
    for m in (text_encoder, vae, unet):
        m.requires_grad_(False)

    # trainable adapter with the same shape as the original LoRA
    unet.add_adapter(LoraConfig(r=info["rank"], lora_alpha=info["alpha"], init_lora_weights="gaussian",
                                target_modules=info["target_modules"]))
    cast_training_params(unet, dtype=torch.float32)       # LoRA params -> fp32 BEFORE loading the weights

    # start from the last complete checkpoint if there is one, else from the original LoRA
    ckpts = sorted(CKPT_DIR.glob("step_*"), key=lambda p: int(p.name.split("_")[1]))
    ckpts = [c for c in ckpts if (c / "state.pt").exists() and (c / "pytorch_lora_weights.safetensors").exists()]
    init_file = (ckpts[-1] if ckpts else ORIGINAL_DIR) / "pytorch_lora_weights.safetensors"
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
    if not (PROC_DIR / "metadata.jsonl").exists():
        raise RuntimeError("Stage 4 has not run yet. Run Stage 3 (collect) and Stage 4 (clean and caption) first.")
    train_ds = DressDataset(PROC_DIR)
    if len(train_ds) == 0:
        raise RuntimeError(f"{PROC_DIR / 'metadata.jsonl'} lists 0 images: Stage 4 found no usable images. "
                           f"Add images to {RAW_DIR}/<category>/ (Stage 3), then run Stage 4 again.")
    if BALANCE_CATEGORIES:
        from collections import Counter
        from torch.utils.data import WeightedRandomSampler
        cat_counts = Counter(r["category"] for r in train_ds.rows)
        weights = [cat_counts[r["category"]] ** -0.5 for r in train_ds.rows]   # square-root balancing
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        loader = DataLoader(train_ds, batch_size=TRAIN_BATCH_SIZE, sampler=sampler, num_workers=0, drop_last=True)
        print("Images per category:", dict(cat_counts))
    else:
        loader = DataLoader(train_ds, batch_size=TRAIN_BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True)
    print(f"Training images: {len(train_ds)}; image views planned: "
          f"{MAX_TRAIN_STEPS * GRAD_ACCUM * TRAIN_BATCH_SIZE} "
          f"(about {MAX_TRAIN_STEPS * GRAD_ACCUM * TRAIN_BATCH_SIZE / len(train_ds):.1f} epochs)")

    optimizer = torch.optim.AdamW(lora_params, lr=LEARNING_RATE, betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8)
    lr_sched = get_scheduler(LR_SCHEDULER, optimizer=optimizer, num_warmup_steps=LR_WARMUP_STEPS,
                             num_training_steps=MAX_TRAIN_STEPS)
    scaler = torch.amp.GradScaler("cuda")
    global_step = 0
    loss_log = []
    if ckpts:
        state = torch.load(ckpts[-1] / "state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"]); lr_sched.load_state_dict(state["lr_scheduler"])
        scaler.load_state_dict(state["scaler"]); global_step = state["step"]; loss_log = state["loss_log"]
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
    out = CKPT_DIR / "validation"; out.mkdir(exist_ok=True)
    grid = image_grid(imgs, cols=len(imgs), labels=[f"step {step} {c}" for c in VALIDATION_CATEGORIES])
    grid.save(out / f"step_{step:05d}.png"); display(grid)
    del vpipe
    unet.train()


def save_checkpoint(step):
    # Write into a temporary folder, then rename: a runtime stop during the write
    # never leaves a half-written step_N folder that the resume code would trust.
    d, tmp = CKPT_DIR / f"step_{step}", CKPT_DIR / f".tmp_step_{step}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    save_lora(unet, tmp)
    torch.save({"optimizer": optimizer.state_dict(), "lr_scheduler": lr_sched.state_dict(),
                "scaler": scaler.state_dict(), "step": step, "loss_log": loss_log}, tmp / "state.pt")
    shutil.rmtree(d, ignore_errors=True)
    tmp.rename(d)
    old = sorted(CKPT_DIR.glob("step_*"), key=lambda p: int(p.name.split("_")[1]))[:-KEEP_CHECKPOINTS]
    for o in old:
        shutil.rmtree(o, ignore_errors=True)

# %%
# Training loop
from tqdm.auto import tqdm


def infinite(dl):
    while True:
        for b in dl:
            yield b


if STAGE5_DONE:
    global_step, MAX_LOOP = 0, 0      # nothing to train: the loop below does not run
else:
    data_iter = infinite(loader)
    pred_type = noise_scheduler.config.prediction_type
    n_skipped = 0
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
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
    scaler.step(optimizer); scaler.update()
    optimizer.zero_grad(set_to_none=True)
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
    save_lora(unet, FINETUNED_DIR)
    verify_original_copy()     # the preserved original must still be unchanged
    ds_counts = pd.Series([r["category"] for r in train_ds.rows]).value_counts().to_dict()
    train_record = {
        "parent_lora": {"repo": info["repo"], "revision": info["revision"], "sha256": info["sha256"]},
        "initialized_from": str(ORIGINAL_DIR / "pytorch_lora_weights.safetensors"),
        "resumed_from_checkpoint": str(init_file) if ckpts else None,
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
    print("Saved fine-tuned LoRA to", FINETUNED_DIR)

if loss_log:
    s, l, _ = zip(*loss_log)
    plt.figure(figsize=(8, 3)); plt.plot(s, l, alpha=0.3, label="loss")
    if len(l) >= 25:
        plt.plot(s[24:], np.convolve(l, np.ones(25) / 25, mode="valid"), label="moving average (25)")
    plt.xlabel("step"); plt.title("Continued training loss"); plt.legend(); plt.show()

free_gpu("unet", "vae", "text_encoder", "optimizer", "lr_sched", "scaler", "loader", "train_ds", "data_iter")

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
assert (FINETUNED_DIR / "pytorch_lora_weights.safetensors").exists(), "Run Stage 5 first."
verify_original_copy()
MODELS = {"base": None, "original": "original", "finetuned": "finetuned"}
STAGE6_DIR = EVAL_DIR / "stage6"
# images of the fine-tuned model are valid only for the weights that made them
ft_sha = sha256_file(FINETUNED_DIR / "pytorch_lora_weights.safetensors")
ft_stamp = STAGE6_DIR / "finetuned" / "weights_sha256.txt"
if ft_stamp.exists() and ft_stamp.read_text().strip() != ft_sha:
    print("The fine-tuned LoRA changed: its old Stage 6 images are generated again.")
    shutil.rmtree(STAGE6_DIR / "finetuned", ignore_errors=True)
(STAGE6_DIR / "finetuned").mkdir(parents=True, exist_ok=True)
ft_stamp.write_text(ft_sha)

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
#
# Long stages can also run as a background job on Colab:
# `python tools/run_cells.py nepali_dress_lora.py "# v2 helpers" "# Stage 7a" "# Stage 7b" "# Stage 7c" "# Stage 7d"`.

# %%
# Stage 7a: captions v2 (restart-safe: reused while its inputs do not change)
CAPTIONS_V2_CSV = DATASET_DIR / "captions_v2.csv"
META_V2 = PROC_DIR / "metadata_v2.jsonl"
HAKU_REVIEW_CSV = DATASET_DIR / "haku_review.csv"   # by-eye labels of the "haku patasi" images
STAGE7A_STAMP = DATASET_DIR / "stage7a_done.json"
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
            raise RuntimeError(f"{r['file']} has the 'haku patasi' label but no row in {HAKU_REVIEW_CSV}")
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
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms as T
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import (AutoencoderKL, DDPMScheduler, UNet2DConditionModel, StableDiffusionPipeline,
                       DPMSolverMultistepScheduler)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import compute_snr, cast_training_params
from diffusers.utils import convert_state_dict_to_diffusers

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

V1_FILE = FINETUNED_DIR / "pytorch_lora_weights.safetensors"
V1_SHA = sha256_file(V1_FILE)
_cfg2 = V2_DIR / "training_config.json"
STAGE7_DONE = (not FORCE_RETRAIN_V2 and (V2_DIR / "pytorch_lora_weights.safetensors").exists() and _cfg2.exists()
               and json.loads(_cfg2.read_text()).get("steps", 0) >= V2_STEPS)
if STAGE7_DONE:
    print(f"Stage 7 is already done ({json.loads(_cfg2.read_text())['steps']} steps). "
          f"Set FORCE_RETRAIN_V2 = True to train again.")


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
    if not META_V2.exists():
        raise RuntimeError("Run Stage 7a first.")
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
    for m in (text_encoder, vae, unet):
        m.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=info["rank"], lora_alpha=info["alpha"], init_lora_weights="gaussian",
                                target_modules=info["target_modules"]))
    text_encoder.add_adapter(LoraConfig(r=info["rank"], lora_alpha=info["alpha"], init_lora_weights="gaussian",
                                        target_modules=TE_TARGETS))      # gaussian A, zero B: starts as a no-op
    cast_training_params(unet, dtype=torch.float32)
    cast_training_params(text_encoder, dtype=torch.float32)

    ckpts_v2 = sorted([c for c in CKPT_V2_DIR.glob("step_*") if (c / "state.pt").exists()],
                      key=lambda p: int(p.name.split("_")[1]))
    state_v2 = None
    if ckpts_v2:
        state_v2 = torch.load(ckpts_v2[-1] / "state.pt", map_location="cpu", weights_only=False)
        set_peft_model_state_dict(unet, state_v2["unet_lora"])
        set_peft_model_state_dict(text_encoder, state_v2["te_lora"])
        n_u, n_t = check_loaded(unet, state_v2["unet_lora"]), check_loaded(text_encoder, state_v2["te_lora"])
        print(f"Resuming v2 from {ckpts_v2[-1].name}: {n_u} UNet + {n_t} text-encoder tensors verified.")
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
    sampler = WeightedRandomSampler(w.tolist(), num_samples=len(w), replacement=True,
                                    generator=torch.Generator().manual_seed(V2_SEED))
    loader_v2 = DataLoader(train_ds_v2, batch_size=1, sampler=sampler, num_workers=0, drop_last=True)

    optimizer = torch.optim.AdamW([{"params": unet_params, "lr": V2_LR_UNET},
                                   {"params": te_params, "lr": V2_LR_TE}],
                                  betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8)
    lr_sched = get_scheduler("cosine", optimizer=optimizer, num_warmup_steps=V2_WARMUP, num_training_steps=V2_STEPS)
    scaler = torch.amp.GradScaler("cuda")
    global_step, loss_log = 0, []
    if state_v2:
        optimizer.load_state_dict(state_v2["optimizer"]); lr_sched.load_state_dict(state_v2["lr_scheduler"])
        scaler.load_state_dict(state_v2["scaler"]); global_step = state_v2["step"]; loss_log = state_v2["loss_log"]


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
    out = CKPT_V2_DIR / "validation"; out.mkdir(exist_ok=True)
    image_grid(imgs, cols=len(imgs), labels=[f"step {step} {n}" for n, _, _ in prompts]).save(out / f"step_{step:05d}.png")
    del vpipe
    unet.train(); text_encoder.train()


def save_checkpoint_v2(step):
    d, tmp = CKPT_V2_DIR / f"step_{step}", CKPT_V2_DIR / f".tmp_step_{step}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    save_lora_v2(tmp)                                   # diffusers file, for evaluation of this checkpoint
    torch.save({"unet_lora": get_peft_model_state_dict(unet), "te_lora": get_peft_model_state_dict(text_encoder),
                "optimizer": optimizer.state_dict(), "lr_scheduler": lr_sched.state_dict(),
                "scaler": scaler.state_dict(), "step": step, "loss_log": loss_log}, tmp / "state.pt")
    shutil.rmtree(d, ignore_errors=True)
    tmp.rename(d)

# %%
# Stage 7c: v2 training loop
from tqdm.auto import tqdm

if STAGE7_DONE:
    global_step, V2_LOOP = 0, 0     # nothing to train: the loop below does not run
else:
    def _infinite(dl):
        while True:
            for b in dl:
                yield b
    data_iter_v2 = _infinite(loader_v2)
    pred_type = noise_scheduler.config.prediction_type
    n_skipped = 0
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
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(unet_params + te_params, 1.0)
    scaler.step(optimizer); scaler.update()
    optimizer.zero_grad(set_to_none=True)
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
    save_lora_v2(V2_DIR)
    verify_original_copy()
    if sha256_file(V1_FILE) != V1_SHA:
        raise RuntimeError("The v1 LoRA file changed during Stage 7. It must stay unchanged.")
    pd.DataFrame(loss_log, columns=["step", "loss", "lr"]).to_csv(V2_DIR / "loss_log.csv", index=False)
    record = {
        "version": "v2", "initialized_from": str(V1_FILE), "initialized_from_sha256": V1_SHA,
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
    print("Saved v2 LoRA to", V2_DIR)
    free_gpu("unet", "vae", "text_encoder", "optimizer", "lr_sched", "scaler", "loader_v2", "train_ds_v2", "data_iter_v2")

# %% [markdown]
# ---
# ## Done
#
# To use the LoRAs that you trained, go back to the app cell (Stage 8, after the Quick start) and
# run it again.
