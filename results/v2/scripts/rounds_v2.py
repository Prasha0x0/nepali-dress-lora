"""Test jobs for v1 vs v2 (design section 6.4). Prompts and negatives come from the notebook itself.

usage:
  rounds_v2.py t1 <out.json>                       Test 1: the Haku Patasi test prompt
  rounds_v2.py t2 <model_key> <strength> <out.json> Test 2: the 6 dresses with training photos
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from run_cells import select_cells, split_cells  # noqa: E402

_src = (ROOT / "nepali_dress_lora.py").read_text(encoding="utf-8")
_cells = split_cells(_src)
NB = {}
_setup = select_cells(_cells, ["import os, re, gc, csv"])[0]["source"]
exec(re.search(r"# =+ CONFIG =+\n(.*?)# =+\n", _setup, re.S).group(1), NB)       # CATEGORIES, EVAL_TEMPLATE, ...
exec(select_cells(_cells, ["# v2 helpers"])[0]["source"], NB)                 # negative_for, ...
CATEGORIES, EVAL_TEMPLATE, negative_for = NB["CATEGORIES"], NB["EVAL_TEMPLATE"], NB["negative_for"]

USER_PROMPT = ("Generate a beautiful young Newari woman wearing traditional Haku Patasi, traditional "
               "ornaments, and Newari hairstyle, standing against a simple white background.")
SEEDS8 = [11, 22, 33, 44, 55, 66, 77, 88]
DRESSES = ["newar", "tharu", "dhaka_topi", "chaubandi_cholo", "gunyu_cholo", "daura_suruwal"]


def app_prompt(text, category):
    """What the app sends (Stage 8 build_prompt)."""
    return f"a photo of a {CATEGORIES[category]['phrase']}, {text}" if category else text


def job(test, model_key, strength, seed, prompt, negative, category, height=768, width=512):
    return {"test": test, "model_key": model_key, "strength": strength, "seed": seed, "prompt": prompt,
            "negative": negative, "category": category or "(none)", "guidance": 9.0, "steps": 30,
            "height": height, "width": width}


def test1():
    jobs = []
    for cat in (None, "newar"):
        for mk, st in (("v1", 1.0), ("v2_1000", 1.0), ("v2_1000", 1.25), ("v2", 1.0), ("v2", 1.25)):
            for s in SEEDS8:
                jobs.append(job("t1", mk, st, s, app_prompt(USER_PROMPT, cat), negative_for(cat), cat))
        for s in SEEDS8:                                   # square size: reported, need not pass
            jobs.append(job("t1_square", "v2", 1.0, s, app_prompt(USER_PROMPT, cat), negative_for(cat), cat,
                            height=512))
    for i, j in enumerate(jobs, 1):
        j["id"] = f"t1_{i:03d}"
    return jobs


def test2(model_key, strength):
    jobs = []
    for c in DRESSES:
        prompt = EVAL_TEMPLATE.format(phrase=CATEGORIES[c]["phrase"])
        for mk, st in (("v1", 1.0), (model_key, strength)):
            for s in SEEDS8[:6]:
                jobs.append(job("t2", mk, st, s, prompt, negative_for(c), c))
    for i, j in enumerate(jobs, 1):
        j["id"] = f"t2_{i:03d}"
    return jobs


if __name__ == "__main__":
    if sys.argv[1] == "t1":
        jobs, out = test1(), sys.argv[2]
    else:
        jobs, out = test2(sys.argv[2], float(sys.argv[3])), sys.argv[4]
    Path(out).write_text(json.dumps(jobs, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(jobs), "jobs ->", out)
