"""v1 vs v2 test images on Colab, with the same base model, scheduler and settings as the app.

usage (on Colab):
  python3 colab_eval_v2.py check
  python3 colab_eval_v2.py gen <jobs.json> <out_dir>

Models: base, v1 (finetuned_lora), v2_<step> (checkpoints_v2/step_<step>), v2 (finetuned_lora_v2).
The "check" mode proves that switching models does not leave the v2 text-encoder adapter active.
Restart-safe: existing images are skipped. Writes <out_dir>/results.csv and <out_dir>.zip.
"""
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

P = Path("/content/drive/MyDrive/nepali_dress_lora")
LORA = "pytorch_lora_weights.safetensors"


def model_dirs():
    d = {"v1": P / "finetuned_lora"}
    for c in sorted((P / "checkpoints_v2").glob("step_*")):
        if (c / LORA).exists():
            d[f"v2_{c.name.split('_')[1]}"] = c
    if (P / "finetuned_lora_v2" / LORA).exists():
        d["v2"] = P / "finetuned_lora_v2"
    return d


def load_pipe(names):
    pipe = StableDiffusionPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5", revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
        torch_dtype=torch.float16)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    dirs = model_dirs()
    for n in names:
        pipe.load_lora_weights(str(dirs[n]), weight_name=LORA, adapter_name=n)
    return pipe


def te_adapters(pipe):
    return set(pipe.get_list_adapters().get("text_encoder", []))


def use_model(pipe, name, strength):
    """Activate one model. A model without a text-encoder part must leave the text encoder at base."""
    if name == "base":
        pipe.disable_lora()
        return
    pipe.enable_lora()
    pipe.set_adapters([name], adapter_weights=[float(strength)])
    if name not in te_adapters(pipe):
        pipe.text_encoder.disable_adapters()


@torch.no_grad()
def te_out(pipe, text="a photo of a Newar woman wearing haku patasi"):
    ids = pipe.tokenizer(text, padding="max_length", max_length=77, return_tensors="pt").input_ids.to("cuda")
    return pipe.text_encoder(ids)[0].float()


def check():
    names = [n for n in model_dirs() if n == "v1" or n.startswith("v2")]
    pipe = load_pipe(names)
    print("adapters:", pipe.get_list_adapters())
    use_model(pipe, "base", 1)
    base = te_out(pipe)
    ok = True
    for n in names + ["base"]:
        use_model(pipe, n, 1.0)
        diff = (te_out(pipe) - base).abs().max().item()
        expect_zero = n in ("base", "v1")
        good = (diff == 0) if expect_zero else (diff > 0)
        ok &= good
        print(f"{n:10s} text-encoder max diff vs base: {diff:.6f} -> {'OK' if good else 'WRONG'}")
    use_model(pipe, "v1", 1.0)
    use_model(pipe, "base", 1.0)
    d = (te_out(pipe) - base).abs().max().item()
    ok &= d == 0
    print(f"after switching back to base: {d:.6f}")
    print("ADAPTER CHECK", "PASSED" if ok else "FAILED")


def gen(jobs_path, out):
    jobs = json.load(open(jobs_path, encoding="utf-8"))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = sorted({j["model_key"] for j in jobs} - {"base"})
    pipe = load_pipe(names)
    res = out / "results.csv"
    done = {r["id"] for r in csv.DictReader(res.open(encoding="utf-8"))} if res.exists() else set()
    fields = list(jobs[0]) + ["tokens", "seconds", "nsfw", "file"]
    with res.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not done:
            w.writeheader()
        for n, j in enumerate(jobs, 1):
            dst = out / f"{j['id']}.png"
            if j["id"] in done and dst.exists():
                continue
            t0 = time.time()
            use_model(pipe, j["model_key"], j["strength"])
            g = torch.Generator("cuda").manual_seed(int(j["seed"]))
            r = pipe(j["prompt"], negative_prompt=j["negative"], num_inference_steps=int(j["steps"]),
                     guidance_scale=float(j["guidance"]), height=int(j["height"]), width=int(j["width"]),
                     generator=g)
            nsfw = bool(r.nsfw_content_detected[0]) if r.nsfw_content_detected else False
            tmp = out / f".{j['id']}.part.png"
            r.images[0].save(tmp)
            tmp.replace(dst)
            ntok = len(pipe.tokenizer(j["prompt"])["input_ids"])
            w.writerow({**j, "tokens": ntok, "seconds": round(time.time() - t0, 1), "nsfw": nsfw, "file": dst.name})
            f.flush()
            print(f"[{n}/{len(jobs)}] {j['id']} {j['model_key']} s={j['strength']} {time.time() - t0:.1f}s", flush=True)
    shutil.make_archive(str(out), "zip", str(out))
    print("ROUND DONE", out)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        gen(sys.argv[2], sys.argv[3])
