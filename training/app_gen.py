"""Make images exactly as the SD 1.5 app makes them in Fast mode, from the jobs file of make_jobs.py.

The prompt code (glossary, translation, dress description, negative prompt) is taken from nepali_dress_lora.py,
so this script always tests the real app path. --lora is the folder of the v2 or v3 LoRA.
"""
import argparse
import ast
import json
from pathlib import Path

import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline
from huggingface_hub import hf_hub_download

from klein_common import atomic, read_jsonl




def app_code(path):
    """Run the top-level code of the prompt part: the dress tables, the helper cell and build_prompt."""
    src = Path(path).read_text(encoding="utf-8")
    cell = next(c for c in src.split("\n# %%") if c.lstrip("\n").startswith("# v2 helpers"))
    want = {"CATEGORIES", "NEW_CATEGORIES", "NEGATIVE_PROMPT", "APP_CATEGORIES", "ANY_DRESS", "LABEL_TO_CAT",
            "MAX_PROMPT_CHARS", "BASE_MODEL", "BASE_REVISION", "HYPER_REPO", "HYPER_FILE", "HYPER_REVISION",
            "NLLB_REVISION", "nllb_name", "SOURCE_LANG", "build_prompt"}
    first, last = [], []
    for node in ast.parse(src).body:
        names = set()
        if isinstance(node, ast.FunctionDef):
            names = {node.name}
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                names |= {t.id} if isinstance(t, ast.Name) else {e.id for e in getattr(t, "elts", []) if isinstance(e, ast.Name)}
        if names & want:
            (first if names & {"CATEGORIES", "NEW_CATEGORIES", "NEGATIVE_PROMPT"} else last).append(node)
    ns = {}
    exec("import json, os, re, random, hashlib, shutil\nfrom pathlib import Path", ns)
    exec(compile(ast.Module(first, []), "config", "exec"), ns)
    exec(cell, ns)
    exec(compile(ast.Module(last, []), "app", "exec"), ns)
    missing = want - set(ns)
    if missing:
        raise SystemExit(f"not found in the app: {missing}")
    return ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--app", required=True)
    ap.add_argument("--lora", required=True)
    a = ap.parse_args()
    ns = app_code(a.app)
    from transformers import AutoTokenizer, M2M100ForConditionalGeneration
    tok = AutoTokenizer.from_pretrained(ns["nllb_name"], revision=ns["NLLB_REVISION"], src_lang=ns["SOURCE_LANG"])
    nllb = M2M100ForConditionalGeneration.from_pretrained(ns["nllb_name"], revision=ns["NLLB_REVISION"], use_safetensors=True,
                                                          dtype=torch.float16).to("cuda").eval()

    def translate(text):
        out = nllb.generate(**tok(text, return_tensors="pt", truncation=True).to("cuda"), max_length=200,
                            forced_bos_token_id=tok.convert_tokens_to_ids("eng_Latn"))
        return tok.batch_decode(out, skip_special_tokens=True)[0]
    ns["nllb_translate"] = translate

    pipe = StableDiffusionPipeline.from_pretrained(ns["BASE_MODEL"], revision=ns["BASE_REVISION"], torch_dtype=torch.float16,
                                                   variant="fp16", safety_checker=None, requires_safety_checker=False)
    pipe.load_lora_weights(a.lora, weight_name="pytorch_lora_weights.safetensors", adapter_name="dress")
    pipe.load_lora_weights(hf_hub_download(ns["HYPER_REPO"], ns["HYPER_FILE"], revision=ns["HYPER_REVISION"]), adapter_name="hyper8")
    pipe.set_adapters(["dress", "hyper8"], [1.0, 1.0])
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    jobs = read_jsonl(a.jobs)
    used = {}
    for j in jobs:
        prompt, negative, note = ns["build_prompt"](j["prompt"], ns["ANY_DRESS"], ns["negative_for"](None))
        used[Path(j["out"]).stem] = {"user": j["prompt"], "used": prompt, "negative": negative}
        if Path(j["out"]).exists():
            continue
        img = pipe(prompt, negative_prompt=negative, num_inference_steps=8, guidance_scale=5.0, height=768, width=512,
                   generator=torch.Generator("cuda").manual_seed(j["seed"])).images[0]
        with atomic(j["out"]) as tmp:
            img.save(tmp)
    Path(jobs[0]["out"]).with_name("prompts_used.json").write_text(json.dumps(used, ensure_ascii=False, indent=1), encoding="utf-8")
    print("GEN_DONE", len(jobs))


if __name__ == "__main__":
    main()
