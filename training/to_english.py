"""Translate the prompts with the app's own steps (glossary, romanized words, NLLB-200 600M) and save them as "prompt_app".
python to_english.py eval_prompts.json nepali_dress_lora.py out.json"""
import json
import sys

import torch
from transformers import AutoTokenizer, M2M100ForConditionalGeneration

from app_gen import app_code

if __name__ == "__main__":
    ns = app_code(sys.argv[2])
    tok = AutoTokenizer.from_pretrained(ns["nllb_name"], revision=ns["NLLB_REVISION"], src_lang=ns["SOURCE_LANG"])
    model = M2M100ForConditionalGeneration.from_pretrained(ns["nllb_name"], revision=ns["NLLB_REVISION"], use_safetensors=True).eval()

    @torch.no_grad()
    def translate(text):
        y = model.generate(**tok(text, return_tensors="pt", truncation=True), max_length=200,
                           forced_bos_token_id=tok.convert_tokens_to_ids("eng_Latn"))
        return tok.batch_decode(y, skip_special_tokens=True)[0]
    data = json.load(open(sys.argv[1], encoding="utf-8"))
    for split in data if isinstance(data, dict) else {"all": 0}:
        for p in data[split] if isinstance(data, dict) else data:
            p["prompt_app"] = ns["prompt_to_english"](p["prompt"], translate)
            if split == "dev" and p["lang"] != "en":
                print(f"{p['id']}\n  APP {p['prompt_app']}\n  REF {p['meaning_en']}", flush=True)
    json.dump(data, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("TRANSLATED")
