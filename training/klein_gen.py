"""Make images with FLUX.2 klein 4B, with or without a LoRA. Safe to run again: it skips finished images.

jobs.jsonl rows: {"out", "prompt", "seed", "w", "h", "refs": [files, optional], "steps_dir": optional}
With "steps_dir" the script also saves the decoded image at every step, from pure noise to the end.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from PIL import Image

from klein_common import BASE, DISTILLED, atomic, encode_texts, free, load_text_encoder, read_jsonl


def decode_latents(pipe, lat, ids):
    z = pipe._unpack_latents_with_ids(lat.float(), ids)
    mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(z)
    std = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps).to(z)
    img = pipe.vae.decode(pipe._unpatchify_latents(z * std + mean).to(pipe.vae.dtype), return_dict=False)[0]
    return pipe.image_processor.postprocess(img.float(), output_type="pil")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--lora", default="")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--base", action="store_true", help="the undistilled model")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--guidance", type=float, default=1.0)
    a = ap.parse_args()
    repo = BASE if a.base else DISTILLED
    jobs = [j for j in read_jsonl(a.jobs) if not Path(j["out"]).exists()]
    if not jobs:
        print("GEN_DONE 0")
        return
    texts = list(dict.fromkeys(j["prompt"] for j in jobs))
    tok, te = load_text_encoder(repo)
    embs = {t: encode_texts(tok, te, [t])[0] for t in texts}
    neg = encode_texts(tok, te, [""])[0] if a.guidance > 1 else None
    del te
    free()

    pipe = Flux2KleinPipeline.from_pretrained(repo, text_encoder=None, tokenizer=None, torch_dtype=torch.float16)
    if a.lora:
        pipe.load_lora_weights(a.lora, adapter_name="dress")
        pipe.set_adapters(["dress"], [a.scale])
        n = sum("lora_B" in k for k, _ in pipe.transformer.named_parameters())
        s = sum(p.float().abs().sum().item() for k, p in pipe.transformer.named_parameters() if "lora_B" in k)
        print(f"LoRA: {n} modules, sum |B| = {s:.1f}", flush=True)
        if not n or not s:
            raise SystemExit("The LoRA did not load.")
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for j in jobs:
        kw = dict(prompt_embeds=embs[j["prompt"]][None].cuda(), height=j["h"], width=j["w"],
                  num_inference_steps=a.steps, guidance_scale=a.guidance,
                  generator=torch.Generator("cuda").manual_seed(j["seed"]))
        if neg is not None:
            kw["negative_prompt_embeds"] = neg[None].cuda()
        if j.get("refs"):
            kw["image"] = [Image.open(r).convert("RGB") for r in j["refs"]]
        frames = []
        if j.get("steps_dir"):
            kw["callback_on_step_end"] = lambda p, i, t, k: (frames.append(k["latents"].detach().clone()), k)[1]
        t = time.time()
        with torch.no_grad():
            img = pipe(**kw).images[0]
        dt = time.time() - t
        if j.get("steps_dir"):
            d = Path(j["steps_dir"])
            d.mkdir(parents=True, exist_ok=True)
            lat, ids = pipe.prepare_latents(1, pipe.transformer.config.in_channels // 4, j["h"], j["w"], torch.float16,
                                            torch.device("cuda"), torch.Generator("cuda").manual_seed(j["seed"]), None)
            with torch.no_grad():
                for i, l in enumerate([lat] + frames):
                    decode_latents(pipe, l, ids.cuda()).save(d / f"step_{i:02d}.png")
        with atomic(j["out"]) as tmp:
            img.save(tmp)
        print(f"{j['out']} {dt:.1f}s peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
    print("GEN_DONE", len(jobs), flush=True)


if __name__ == "__main__":
    main()
