"""Make the prompt translator of the app from Gemma 4 E4B: text part only, a vocabulary for Nepali and English, 4 bits.

The result is a normal transformers model (Gemma4ForCausalLM) with fewer token rows. Its folder also has
token_ids.json (the original token ids that are left, in the order of the new rows) and prompt.json (the rules, two
examples and the word list that the app sends with each prompt).

It needs a GPU with 16 GB, 40 GB of normal memory, and: transformers, bitsandbytes, accelerate, wordfreq
python make_translator.py <out folder>
"""
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig, Gemma4ForCausalLM
from wordfreq import top_n_list

BASE, REVISION = "google/gemma-4-E4B-it", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
PROMPT = Path(__file__).with_name("translator_prompt.json")
LATIN = re.compile(r"[\u2581 -~\n\t\u2018\u2019\u201c\u201d\u2013\u2014\u2026\u00d7\u00b0]+")
NEPALI = re.compile(r"[\u2581\u0900-\u097f\u200c\u200d]+")


def wanted(tok, prompt):
    """The token ids to keep: every Devanagari piece, English words, short pieces, and the pieces of the word list."""
    chat = tok.apply_chat_template(prompt["messages"] + [{"role": "user", "content": "x"}], add_generation_prompt=True, tokenize=False)
    listed = " ".join(f"{f.rstrip('*')} {w['en']}" for w in prompt["words"] for f in w["roman"] or [""])
    endings = [f"{f.rstrip('*')}{e}" for w in prompt["words"] for f in w["roman"] if f.endswith("*")
               for e in ("dai", "eko", "eki", "era", "ne", "nu", "iraheko", "iraheki")]
    keep = set(tok.all_special_ids) | set(tok(chat + " " + listed + " " + " ".join(endings), add_special_tokens=False)["input_ids"])
    english = set(top_n_list("en", 40000))
    for i, piece in enumerate(tok.convert_ids_to_tokens(list(range(len(tok))))):
        word = piece.replace("\u2581", "")
        if re.fullmatch(r"<0x[0-9A-F]{2}>", piece) or (word and NEPALI.fullmatch(piece)):
            keep.add(i)
        elif LATIN.fullmatch(piece):
            letters = re.fullmatch(r"[A-Z]?[a-z]*", word)
            if (not re.search(r"[A-Za-z]", word) and len(word) <= 3) or (letters and word.lower() in english) \
                    or (re.fullmatch(r"[a-z]+", word) and (len(word) <= 4 or not piece.startswith("\u2581"))) or len(word) == 1:
                keep.add(i)
    return sorted(keep)


def main(out):
    if out.exists():
        sys.exit(f"{out} exists already. Give a new folder.")
    prompt = json.loads(PROMPT.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    keep = wanted(tok, prompt)
    new = {old: i for i, old in enumerate(keep)}
    print(f"{len(tok)} tokens, {len(keep)} stay", flush=True)

    full = AutoModelForImageTextToText.from_pretrained(BASE, revision=REVISION, dtype=torch.float16).eval()
    text, cfg, g = full.model.language_model, full.config.get_text_config(), full.generation_config
    for table in (text.embed_tokens, text.embed_tokens_per_layer):
        table.weight = torch.nn.Parameter(table.weight.data[torch.tensor(keep)].clone(), requires_grad=False)
        table.num_embeddings = len(keep)
        if table.padding_idx is not None:
            table.padding_idx = new[tok.pad_token_id]
    ends = g.eos_token_id if isinstance(g.eos_token_id, list) else [g.eos_token_id]
    ids = {"pad_token_id": new[tok.pad_token_id], "bos_token_id": new[tok.bos_token_id], "eos_token_id": [new[e] for e in ends if e in new]}
    cfg.update({"vocab_size": len(keep), "vocab_size_per_layer_input": len(keep), "tie_word_embeddings": True, **ids})
    with torch.device("meta"):
        small = Gemma4ForCausalLM(cfg)
    small.model = text
    small.lm_head = torch.nn.Linear(cfg.hidden_size, len(keep), bias=False, device="meta")
    small.lm_head.weight = text.embed_tokens.weight
    small.generation_config.update(do_sample=False, **ids)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        small.save_pretrained(folder, max_shard_size="20GB")
        del full, text, small
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.float16, llm_int8_skip_modules=["lm_head", "per_layer_model_projection"])
        model = Gemma4ForCausalLM.from_pretrained(folder, dtype=torch.float16, quantization_config=quant, device_map={"": 0})
        out.mkdir()
        model.save_pretrained(out, max_shard_size="10GB")
    tok.save_pretrained(out)
    (out / "token_ids.json").write_text(json.dumps(keep), encoding="utf-8")
    shutil.copy(PROMPT, out / "prompt.json")
    print("saved", {f.name: f"{f.stat().st_size / 1e6:.1f} MB" for f in sorted(out.iterdir())})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
