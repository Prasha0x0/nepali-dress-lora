"""Run one test round on the live Gradio app. Restart-safe: images that exist are skipped.

usage: run_round.py <round> <app_url> <out_dir>
"""
import csv
import json
import shutil
import sys
import time
from pathlib import Path

from gradio_client import Client
from transformers import CLIPTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from rounds import ROUNDS  # noqa: E402

rnd, url, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
img_dir = out / rnd
img_dir.mkdir(parents=True, exist_ok=True)
jobs = ROUNDS[rnd]()
(out / f"{rnd}_jobs.json").write_text(json.dumps(jobs, indent=1, ensure_ascii=False), encoding="utf-8")

tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
res_path = out / f"{rnd}_results.csv"
done = set()
if res_path.exists():
    with res_path.open(encoding="utf-8") as f:
        done = {r["id"] for r in csv.DictReader(f)}
fields = list(jobs[0]) + ["prompt_en", "seed_used", "tokens", "truncated", "seconds", "path"]
new_file = not res_path.exists()
client = Client(url, verbose=False)

with res_path.open("a", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    if new_file:
        w.writeheader()
    for n, j in enumerate(jobs, 1):
        dst = img_dir / f"{j['id']}.png"
        if j["id"] in done and dst.exists():
            continue
        for attempt in range(3):
            try:
                t0 = time.time()
                img, prompt_en, seed_used = client.predict(
                    j["prompt"], j["category"], j["model"], j["strength"], j["steps"], j["guidance"],
                    j["seed"], j["negative"], api_name="/app_generate")
                break
            except Exception as e:  # tunnel hiccup: retry
                print(f"{j['id']} attempt {attempt + 1} failed: {e}", flush=True)
                time.sleep(5)
        else:
            raise SystemExit(f"{j['id']} failed 3 times")
        shutil.copy(img, dst)
        ntok = len(tok(prompt_en)["input_ids"])          # includes start and end tokens
        w.writerow({**j, "prompt_en": prompt_en, "seed_used": seed_used, "tokens": ntok,
                    "truncated": ntok > 77, "seconds": round(time.time() - t0, 1), "path": str(dst)})
        f.flush()
        print(f"[{n}/{len(jobs)}] {j['id']} {j['group']} {j['model_key']} tok={ntok} "
              f"{time.time() - t0:.1f}s", flush=True)
print("round done:", rnd)
