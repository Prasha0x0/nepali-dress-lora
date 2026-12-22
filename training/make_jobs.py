"""Write a jobs file for klein_gen.py. Every system gets the same seed for the same prompt."""
import argparse
import json
import zlib
from pathlib import Path

from dress_text import detect, enrich


def seed_of(pid, n=0):
    return zlib.crc32(f"v3-{pid}-{n}".encode()) % 1_000_000


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="eval_prompts.json")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--system", required=True, help="output folder name")
    ap.add_argument("--out", default="../gen")
    ap.add_argument("--enrich", default="", help="look from details.json: main, A, B or C")
    ap.add_argument("--field", default="prompt", help="prompt, or prompt_app (translated by to_english.py)")
    ap.add_argument("--dress", default="")
    ap.add_argument("--size", default="640x960")
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))
    n = 0
    with open(f"jobs_{a.split}_{a.system}.jsonl", "w", encoding="utf-8") as f:
        for p in json.loads(Path(a.prompts).read_text(encoding="utf-8"))[a.split]:
            if detect(p[a.field]) != p["dress"]:
                raise SystemExit(f"dress not detected: {p['id']} {p[a.field]}")
            if a.dress and p["dress"] not in a.dress.split(","):
                continue
            f.write(json.dumps({"out": f"{a.out}/{a.split}/{a.system}/{p['id']}.png", "seed": seed_of(p["id"]), "w": w, "h": h,
                                "prompt": enrich(p[a.field], a.enrich) if a.enrich else p[a.field]}, ensure_ascii=False) + "\n")
            n += 1
    print(n, "jobs")
