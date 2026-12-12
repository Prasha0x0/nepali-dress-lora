"""Generate a test round directly on the Colab runtime (same model, LoRA and settings as the app).

usage (on Colab): python3 colab_gen.py <jobs.json> <out_dir>
Restart-safe: existing images are skipped. Writes <out_dir>/results.csv and <out_dir>.zip at the end.
"""
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

jobs = json.load(open(sys.argv[1], encoding="utf-8"))
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
FT_DIR = "/content/drive/MyDrive/nepali_dress_lora/finetuned_lora"

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
    torch_dtype=torch.float16)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to("cuda")
pipe.set_progress_bar_config(disable=True)
pipe.load_lora_weights(FT_DIR, weight_name="pytorch_lora_weights.safetensors", adapter_name="ft")
tok = pipe.tokenizer

res = out / "results.csv"
done = {r["id"] for r in csv.DictReader(res.open(encoding="utf-8"))} if res.exists() else set()
fields = list(jobs[0]) + ["prompt_en", "seed_used", "tokens", "truncated", "seconds", "nsfw", "file"]
with res.open("a", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    if not done:
        w.writeheader()
    for n, j in enumerate(jobs, 1):
        dst = out / f"{j['id']}.png"
        if j["id"] in done and dst.exists():
            continue
        t0 = time.time()
        if j["model_key"] == "base":
            pipe.disable_lora()
        else:
            pipe.enable_lora()
            pipe.set_adapters(["ft"], adapter_weights=[float(j["strength"])])
        g = torch.Generator("cuda").manual_seed(int(j["seed"]))
        r = pipe(j["prompt"], negative_prompt=j["negative"], num_inference_steps=int(j["steps"]),
                 guidance_scale=float(j["guidance"]), height=int(j.get("height", 512)), width=512,
                 generator=g)
        img = r.images[0]
        nsfw = bool(r.nsfw_content_detected[0]) if r.nsfw_content_detected else False
        tmp = out / f".{j['id']}.part.png"
        img.save(tmp)
        tmp.replace(dst)
        ntok = len(tok(j["prompt"])["input_ids"])
        w.writerow({**j, "prompt_en": j["prompt"], "seed_used": j["seed"], "tokens": ntok,
                    "truncated": ntok > 77, "seconds": round(time.time() - t0, 1), "nsfw": nsfw,
                    "file": dst.name})
        f.flush()
        print(f"[{n}/{len(jobs)}] {j['id']} {j['model_key']} str {j['strength']} tok {ntok} "
              f"{time.time() - t0:.1f}s nsfw={nsfw}", flush=True)
shutil.make_archive(str(out), "zip", str(out))
print("ROUND DONE", out)
