"""Turn a Nepali, romanized or mixed prompt into English with the text encoder of klein (Qwen3 4B), in 4 bits.
No second translator is needed. python qwen_translate.py prompts.json split out.json"""
import json
import re
import sys
import time

import torch

RULES = ("Translate this image prompt into one plain English image prompt. It can be Nepali in Devanagari, Nepali in Latin letters, "
         "English, or a mix. Keep every detail: who, age, action, objects, place, light, camera view. Add nothing. "
         "Keep these dress and ornament names as names: haku patasi (हाकुपटासी), gunyu cholo (गुन्यूचोलो), chaubandi cholo (चौबन्दी चोलो), "
         "bakkhu (बख्खु), patuka (पटुका), pote (पोते), tilhari (तिलहरी), sirbandi (शिरबन्दी), pangden (पाङ्देन), tayo (तायो). "
         "Words: mahila = woman, hajuraama = grandmother, adhabainse = middle-aged, yuwati = young woman, lagayeki = wearing. "
         "Answer with the English prompt only.")
SHOTS = [("गुन्यूचोलो लगाएकी अधबैँसे महिला कुवाबाट पानी तान्दै", "A middle-aged woman in gunyu cholo drawing water from a well"),
         ("Bakkhu lagayeki hajuraama aago tapdai, najikaiko photo", "A close photo of a grandmother in bakkhu warming herself by a fire")]


def needs_translation(text):
    return bool(re.search("[ऀ-ॿ]", text)) or bool(re.search(
        r"\b(lagaye?k[io]|lagaera|mahila|hajura+ma|yuwati|keti|ko|ma|ra|lai|sanga|garda[i]?|gareko|dekhau|dekhaau|banau|chha|bhayeko)\b", text, re.I))


@torch.no_grad()
def translate(model, tok, text):
    msgs = [{"role": "system", "content": RULES}]
    for a, b in SHOTS:
        msgs += [{"role": "user", "content": a}, {"role": "assistant", "content": b}]
    msgs.append({"role": "user", "content": text})
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    x = tok(s, return_tensors="pt").to(model.device)
    y = model.generate(**x, max_new_tokens=160, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip().strip('"')


if __name__ == "__main__":
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3ForCausalLM
    from klein_common import DISTILLED
    tok = AutoTokenizer.from_pretrained(DISTILLED, subfolder="tokenizer")
    if "--cpu" in sys.argv:
        model = Qwen3ForCausalLM.from_pretrained(DISTILLED, subfolder="text_encoder", dtype=torch.bfloat16).eval()
    else:
        model = Qwen3ForCausalLM.from_pretrained(DISTILLED, subfolder="text_encoder", device_map={"": 0}, dtype=torch.float16,
                                                 quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                                                        bnb_4bit_compute_dtype=torch.float16))
    print(f"GPU: {torch.cuda.memory_allocated() / 2 ** 30:.2f} GiB, tied head: {model.config.tie_word_embeddings}", flush=True)
    out = []
    for p in json.load(open(sys.argv[1], encoding="utf-8"))[sys.argv[2]]:
        if not needs_translation(p["prompt"]):
            continue
        t = time.time()
        r = translate(model, tok, p["prompt"])
        out.append({**p, "qwen_en": r})
        print(f"{p['id']} {time.time() - t:.1f}s\n  IN   {p['prompt']}\n  QWEN {r}\n  REF  {p['meaning_en']}", flush=True)
    json.dump(out, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
