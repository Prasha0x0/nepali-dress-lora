"""Train SD 1.5 v3: continue the v2 LoRA (UNet and text encoder, rank 8) on the v3 photos. One T4, fp16.

The manifest is the same as for klein. SD 1.5 reads 77 English tokens, so only captions in English are used:
rows can have "captions_sd"; otherwise the captions without Devanagari are taken.
"""
import argparse
import json
import math
import os
import random
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import DDPMScheduler, StableDiffusionPipeline
from diffusers.training_utils import compute_snr
from diffusers.utils import convert_state_dict_to_diffusers
from peft.utils import get_peft_model_state_dict
from PIL import Image

from klein_common import atomic, crop_to, face_weight, read_jsonl

BASE, REV = "stable-diffusion-v1-5/stable-diffusion-v1-5", "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
SIZES = [(512, 512), (512, 640), (640, 512), (512, 768), (768, 512)]


def newest(out):
    return next((p for p in sorted(Path(out).glob("step_*"), reverse=True) if (p / "state.pt").exists()), None)


def main():
    ap = argparse.ArgumentParser()
    for n in ("manifest", "images", "cache", "out", "init"):
        ap.add_argument(f"--{n}", required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-te", type=float, default=5e-5)
    ap.add_argument("--shares", required=True)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=43)
    a = ap.parse_args()
    out, cache = Path(a.out), Path(a.cache)
    out.mkdir(parents=True, exist_ok=True)
    resume = newest(out)
    pipe = StableDiffusionPipeline.from_pretrained(BASE, revision=REV, torch_dtype=torch.float16, safety_checker=None,
                                                   requires_safety_checker=False)
    pipe.load_lora_weights(str(resume or a.init), adapter_name="default")
    print("start from", resume or a.init, flush=True)
    pipe.to("cuda")
    unet, te, vae, tok = pipe.unet, pipe.text_encoder, pipe.vae, pipe.tokenizer
    sched = DDPMScheduler.from_pretrained(BASE, revision=REV, subfolder="scheduler")

    rows = read_jsonl(a.manifest)
    if any("faces" not in r or "size" not in r for r in rows):
        raise SystemExit("The manifest has no face boxes. Run faces.py first.")
    groups = {}
    for r in rows:
        f = cache / "latent_sd15" / f"{r['id']}.pt"
        if not f.exists():
            im = Image.open(Path(a.images) / r["file"])
            ratio = math.log(im.width / im.height)
            size = min(SIZES, key=lambda b: abs(math.log(b[0] / b[1]) - ratio))
            x = torch.from_numpy(np.asarray(crop_to(im, size, r.get("crop_y", 0.4))).copy()).permute(2, 0, 1)[None]
            with torch.no_grad(), atomic(f) as tmp:
                d = vae.encode((x.cuda().float() / 127.5 - 1).half()).latent_dist
                torch.save((d.mode() * vae.config.scaling_factor).cpu(), tmp)
        r["sd"] = r.get("captions_sd") or [c for c in r["captions"] if not re.search("[ऀ-ॿ]", c)]
        groups.setdefault(r.get("group", r["dress"]), []).append(r)
    del pipe.vae, vae
    torch.cuda.empty_cache()
    shares = json.loads(a.shares)
    if set(shares) != set(groups):
        raise SystemExit(f"groups {set(groups)} and shares {set(shares)} do not match")

    ps = []
    for m in (unet, te):
        m.requires_grad_(False)
        mine = [p for n, p in m.named_parameters() if "lora_" in n]
        for p in mine:
            p.data = p.data.float()
            p.requires_grad_(True)
        ps.append(mine)
    if not ps[0] or not ps[1]:
        raise SystemExit("The start LoRA must have UNet and text encoder parts.")
    print("tensors:", len(ps[0]), len(ps[1]), "images:", {g: len(v) for g, v in groups.items()}, flush=True)
    unet.enable_gradient_checkpointing()
    unet.train()
    opt = torch.optim.AdamW([{"params": ps[0], "base": a.lr}, {"params": ps[1], "base": a.lr_te}], lr=a.lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 13)
    step = 0
    if resume:
        st = torch.load(resume / "state.pt", map_location="cuda", weights_only=True)
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        step = st["step"]
    t0, s0, hist, bad = time.time(), step, [], 0
    while step < a.steps:
        k = min(1, (step + 1) / 100) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for g in opt.param_groups:
            g["lr"] = g["base"] * k
        tot = 0.0
        for m in range(a.accum):
            rnd = random.Random(f"{a.seed}-{step}-{m}")
            gen = torch.Generator("cuda").manual_seed(rnd.randrange(2 ** 31))
            r = rnd.choice(groups[rnd.choices(list(shares), list(shares.values()))[0]])
            text = "" if rnd.random() < 0.05 else rnd.choice(r["sd"])
            z = torch.load(cache / "latent_sd15" / f"{r['id']}.pt", weights_only=True).cuda().float()
            noise = torch.randn(z.shape, generator=gen, device="cuda")
            t = torch.randint(0, 1000, (1,), generator=gen, device="cuda")
            ids = tok(text, max_length=77, padding="max_length", truncation=True, return_tensors="pt").input_ids.cuda()
            with torch.autocast("cuda", torch.float16):
                pred = unet(sched.add_noise(z, noise, t), t, te(ids, return_dict=False)[0], return_dict=False)[0]
            snr = compute_snr(sched, t)
            m_face = face_weight(r["faces"], r["size"], (z.shape[-1] * 8, z.shape[-2] * 8), 8, r.get("crop_y", 0.4)).cuda()[None, None]
            err = (pred.float() - noise) ** 2
            loss = (err * m_face).sum() / (m_face.sum() * 4).clamp(min=1) * (snr.clamp(max=5.0) / snr).mean()   # no weight on faces
            scaler.scale(loss / a.accum).backward()
            tot += loss.item() / a.accum
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(ps[0] + ps[1], 1.0)
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if scaler.get_scale() < before:
            bad += 1
            if bad > 50 or not math.isfinite(tot):
                raise SystemExit("Too many overflows, or the loss is not finite.")
            continue
        step += 1
        hist.append(tot)
        with open(out / "loss.csv", "a") as f:
            f.write(f"{step},{tot:.5f}\n")
        if step % 25 == 0:
            print(f"step {step} loss {np.mean(hist[-50:]):.4f} {(time.time() - t0) / (step - s0):.2f} s/step", flush=True)
        if step % a.save_every == 0 or step == a.steps:
            tmp, final = out / "tmp_ckpt", out / f"step_{step:06d}"
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir()
            StableDiffusionPipeline.save_lora_weights(
                str(tmp), unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)),
                text_encoder_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(te)))
            torch.save({"opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step}, tmp / "state.pt")
            (tmp / "config.json").write_text(json.dumps(vars(a), indent=1))
            shutil.rmtree(final, ignore_errors=True)
            os.replace(tmp, final)
            print("saved", final.name, flush=True)
    print("TRAIN_DONE", step, flush=True)


if __name__ == "__main__":
    main()
