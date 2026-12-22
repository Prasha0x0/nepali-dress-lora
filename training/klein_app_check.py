"""Check that klein 4B runs as an app on a free Colab T4 (15 GB GPU, 12 GB RAM): everything stays on the GPU,
with the text encoder in 4 bits. Prints load time, seconds per image, peak GPU memory and peak RAM."""
import argparse
import json
import resource
import time
from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3ForCausalLM

from klein_common import DISTILLED, read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--jobs", required=True)
ap.add_argument("--lora", default="")
ap.add_argument("--out", required=True)
a = ap.parse_args()
t = time.time()
te = Qwen3ForCausalLM.from_pretrained(DISTILLED, subfolder="text_encoder", device_map={"": 0}, dtype=torch.float16,
                                      quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                                             bnb_4bit_compute_dtype=torch.float16))
print(f"text encoder on the GPU: {torch.cuda.memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
pipe = Flux2KleinPipeline.from_pretrained(DISTILLED, text_encoder=te, tokenizer=AutoTokenizer.from_pretrained(DISTILLED, subfolder="tokenizer"),
                                          torch_dtype=torch.float16, device_map="cuda")
if a.lora:
    pipe.load_lora_weights(a.lora)
pipe.set_progress_bar_config(disable=True)
load = time.time() - t
times = []
for j in read_jsonl(a.jobs):
    t = time.time()
    img = pipe(prompt=j["prompt"], height=j["h"], width=j["w"], num_inference_steps=4, guidance_scale=1.0,
               generator=torch.Generator("cuda").manual_seed(j["seed"])).images[0]
    times.append(time.time() - t)
    p = Path(a.out) / Path(j["out"]).name
    p.parent.mkdir(parents=True, exist_ok=True)
    img.save(p)
    print(p.name, f"{times[-1]:.1f} s", flush=True)
print("CHECK_DONE", json.dumps({"load_s": round(load), "median_s": round(sorted(times[1:])[len(times[1:]) // 2], 2),
                                "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                                "peak_ram_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)}))
