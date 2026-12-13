"""Benchmark text-to-image setups with the same prompts and seeds.

Usage: python bench.py <config_key> [--seeds 11,22,33] [--prompts all|key,key]
Writes /content/bench/out/<key>/<prompt>_s<seed>.png and appends to /content/bench/results.jsonl.
GPU memory is capped at T4_GB (default 15.0 GiB usable, like a 16 GB T4) unless NO_CAP=1.
"""
import argparse, gc, json, os, sys, time
from pathlib import Path

import torch

ROOT = Path(os.environ.get("BENCH_ROOT", "/content/bench"))
OUT = ROOT / "out"
REPO = Path(os.environ.get("BENCH_REPO", "/content/nepali-dress-lora"))
PROMPTS = json.loads((ROOT / "prompts.json").read_text())

NEG_W = ("man, male, boy, cap, hat, portrait, headshot, half body, lehenga, pink, magenta, purple, "
         "gold embroidery, face paint, close-up, cropped head, blurry, low quality, distorted, deformed, "
         "extra limbs, bad hands, watermark, text, cartoon, illustration")
NEG_M = ("woman, female, portrait, headshot, half body, lehenga, pink, magenta, purple, gold embroidery, "
         "face paint, close-up, cropped head, blurry, low quality, distorted, deformed, extra limbs, "
         "bad hands, watermark, text, cartoon, illustration")
MEN = {"daura_suruwal", "dhaka_topi"}


def neg_for(key):
    return NEG_M if key in MEN else NEG_W


# ---- configs: each returns (pipe, call_kwargs_fn) ------------------------------------------
def cfg_sd15_v2():
    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
    pipe = StableDiffusionPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5", revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
        torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(str(REPO / "results/finetuned_lora_v2"), adapter_name="v2")
    pipe.to("cuda")
    return pipe, lambda k: dict(negative_prompt=neg_for(k), num_inference_steps=30, guidance_scale=9.0,
                                height=768, width=512)


CONFIGS = {"sd15_v2": cfg_sd15_v2}
EXTRA = ROOT / "configs_extra.py"
if EXTRA.exists():  # more configs, added after the research
    ns = {"torch": torch, "REPO": REPO, "neg_for": neg_for}
    exec(EXTRA.read_text(), ns)
    CONFIGS.update(ns["EXTRA_CONFIGS"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("--seeds", default="11,22,33")
    ap.add_argument("--prompts", default="all")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    keys = list(PROMPTS) if a.prompts == "all" else a.prompts.split(",")
    if os.environ.get("NO_CAP") != "1":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(os.environ.get("T4_GB", "15.0")) * 2**30 / total))
    out = OUT / a.key
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pipe, kw = CONFIGS[a.key]()
    load_s = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    rows, first = [], True
    for k in keys:
        for s in seeds:
            g = torch.Generator("cuda").manual_seed(s)
            torch.cuda.synchronize(); t = time.time()
            img = pipe(prompt=PROMPTS[k], generator=g, **kw(k)).images[0]
            torch.cuda.synchronize(); dt = time.time() - t
            img.save(out / f"{k}_s{s}.png")
            rows.append(dict(config=a.key, prompt=k, seed=s, seconds=round(dt, 2), warmup=first,
                             size=f"{img.width}x{img.height}"))
            print(f"{a.key} {k} s{s} {dt:.1f}s", flush=True)
            first = False
    peak = torch.cuda.max_memory_allocated() / 2**30
    timed = [r["seconds"] for r in rows if not r["warmup"]]
    summary = dict(config=a.key, summary=True, load_s=round(load_s, 1), peak_gib=round(peak, 2),
                   median_s=round(sorted(timed)[len(timed) // 2], 2) if timed else None, n=len(rows),
                   gpu=torch.cuda.get_device_name(0))
    with open(ROOT / "results.jsonl", "a") as f:
        for r in rows + [summary]:
            f.write(json.dumps(r) + "\n")
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
