"""Shared helpers for the FLUX.2 klein 4B LoRA scripts."""
import gc
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

import torch

BASE = "black-forest-labs/FLUX.2-klein-base-4B"      # train on this
DISTILLED = "black-forest-labs/FLUX.2-klein-4B"      # run on this (4 steps)

# (width, height). All sizes are multiples of 16. "lo" is about 0.39 MP, "hi" is about 0.6 MP.
BUCKETS = {
    "lo": [(512, 768), (544, 704), (576, 672), (624, 624), (672, 576), (704, 544), (768, 512)],
    "hi": [(640, 960), (688, 880), (720, 848), (784, 784), (848, 720), (880, 688), (960, 640)],
}


def pick_bucket(w, h, level="lo"):
    r = math.log(w / h)
    return min(BUCKETS[level], key=lambda b: abs(math.log(b[0] / b[1]) - r))


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


@contextmanager
def atomic(path):
    """Write to a temporary file, then rename it. A kill can not leave a half file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp{os.getpid()}_{path.name}")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def free():
    gc.collect()
    torch.cuda.empty_cache()


def load_text_encoder(repo=BASE):
    from transformers import AutoTokenizer, Qwen3ForCausalLM
    tok = AutoTokenizer.from_pretrained(repo, subfolder="tokenizer")
    te = Qwen3ForCausalLM.from_pretrained(repo, subfolder="text_encoder", dtype=torch.float16).to("cuda").eval()
    return tok, te


@torch.no_grad()
def encode_texts(tok, te, texts, max_len=512):
    """Exactly the embeddings that Flux2KleinPipeline makes: 512 tokens, layers 9, 18 and 27."""
    from diffusers import Flux2KleinPipeline
    return Flux2KleinPipeline._get_qwen3_prompt_embeds(te, tok, texts, max_sequence_length=max_len).cpu()


def load_vae(repo=BASE):
    from diffusers import AutoencoderKLFlux2
    return AutoencoderKLFlux2.from_pretrained(repo, subfolder="vae", torch_dtype=torch.float32).to("cuda").eval()


@torch.no_grad()
def encode_image(vae, img):
    """PIL image (already cropped) to the normalized, patchified latent (128, h/16, w/16)."""
    import numpy as np
    from diffusers import Flux2KleinPipeline as P
    x = torch.from_numpy(np.asarray(img.convert("RGB")).copy()).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1
    z = P._patchify_latents(vae.encode(x).latent_dist.mode())
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(z)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(z)
    return ((z - mean) / std)[0].half().cpu()


def face_weight(faces, img_size, size, cell, cy=0.4):
    """Loss weight for each latent cell of the cropped photo: 0 where a face is, 1 elsewhere. The boxes are fractions
    of the whole photo; this follows the same resize and crop as crop_to()."""
    w, h = size
    s = max(w / img_size[0], h / img_size[1])
    rw, rh = max(w, round(img_size[0] * s)), max(h, round(img_size[1] * s))
    x, y = (rw - w) // 2, round((rh - h) * cy)
    m = torch.ones(h // cell, w // cell)
    for a, b, c, d in faces or []:
        x0, x1 = (a * rw - x) / cell, (c * rw - x) / cell
        y0, y1 = (b * rh - y) / cell, (d * rh - y) / cell
        m[max(0, math.floor(y0)):max(0, math.ceil(y1)), max(0, math.floor(x0)):max(0, math.ceil(x1))] = 0
    return m


def crop_to(img, size, cy=0.4):
    """Resize to cover `size`, then crop. The crop keeps more of the top, so heads stay in the frame."""
    from PIL import Image
    w, h = size
    s = max(w / img.width, h / img.height)
    img = img.convert("RGB").resize((max(w, round(img.width * s)), max(h, round(img.height * s))), Image.LANCZOS)
    x, y = (img.width - w) // 2, round((img.height - h) * cy)
    return img.crop((x, y, x + w, y + h))
