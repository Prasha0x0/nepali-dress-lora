"""Cache text embeddings and latents for LoRA training. Safe to run again: it skips finished files.

manifest.jsonl rows: {"id", "file", "captions": [..], "dress"}. Paths are relative to --images.
"""
import argparse
import hashlib
from pathlib import Path

import torch
from PIL import Image

from klein_common import atomic, crop_to, encode_image, encode_texts, free, load_text_encoder, load_vae, pick_bucket, read_jsonl


def text_file(cache, text):
    return cache / "text" / (hashlib.sha1(text.encode("utf-8")).hexdigest()[:20] + ".pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--levels", default="lo")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--check", action="store_true", help="only say if the cache is complete (exit code 0)")
    a = ap.parse_args()
    cache = Path(a.cache)
    (cache / "text").mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(a.manifest)

    texts = [t for t in dict.fromkeys([""] + [c for r in rows for c in r["captions"]]) if not text_file(cache, t).exists()]
    todo = [(lv, r) for lv in a.levels.split(",") for r in {r["id"]: r for r in rows}.values()
            if not (cache / f"latent_{lv}" / f"{r['id']}.pt").exists()]
    if a.check:
        print("missing texts:", len(texts), "missing latents:", len(todo), flush=True)
        raise SystemExit(bool(texts or todo))
    if texts:
        tok, te = load_text_encoder()
        for i in range(0, len(texts), a.batch):
            chunk = texts[i:i + a.batch]
            for t, e in zip(chunk, encode_texts(tok, te, chunk)):
                with atomic(text_file(cache, t)) as tmp:
                    torch.save(e.clone(), tmp)
            if i // a.batch % 20 == 0:
                print(f"text {i + len(chunk)}/{len(texts)}", flush=True)
        del te
        free()

    if not todo:
        print("PREP_DONE", len(rows), "images (complete cache)", flush=True)
        return
    vae = load_vae()
    for level in a.levels.split(","):
        d = cache / f"latent_{level}"
        d.mkdir(exist_ok=True)
        for n, r in enumerate(rows):
            f = d / f"{r['id']}.pt"
            if f.exists():
                continue
            with Image.open(Path(a.images) / r["file"]) as im:
                size = pick_bucket(im.width, im.height, level)
                with atomic(f) as tmp:
                    torch.save(encode_image(vae, crop_to(im, size, r.get("crop_y", 0.4))), tmp)
            if n % 50 == 0:
                print(f"latent {level} {n}/{len(rows)}", flush=True)
    print("PREP_DONE", len(rows), "images", flush=True)


if __name__ == "__main__":
    main()
