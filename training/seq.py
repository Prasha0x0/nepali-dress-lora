"""Save real denoising sequences for the site: the decoded image at every step, from pure noise to the end.

  python seq.py jobs --prompts show_prompts.json --out ../seq --name distilled4        (writes jobs_seq_<name>.jsonl)
  python seq.py pack --out ../seq --name distilled4 --steps 4 --model "..." --lora "..." (WebP frames and sequences.json)
"""
import argparse
import json
from pathlib import Path

from PIL import Image

from dress_text import enrich
from make_jobs import seed_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["jobs", "pack"])
    ap.add_argument("--prompts", default="show_prompts.json")
    ap.add_argument("--out", default="../seq")
    ap.add_argument("--name", required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--try-seed", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--model", default="")
    ap.add_argument("--lora", default="")
    a = ap.parse_args()
    rows = [r for r in json.loads(Path(a.prompts).read_text(encoding="utf-8")) if not a.only or r["id"] in a.only.split(",")]
    root = Path(a.out) / a.name
    if a.cmd == "jobs":
        with open(f"jobs_seq_{a.name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"out": str(root / r["id"] / "final.png"), "steps_dir": str(root / r["id"] / "png"),
                                    "prompt": enrich(r[f"prompt_{a.lang}"]), "seed": seed_of(r["id"], a.try_seed), "w": 640, "h": 960},
                                   ensure_ascii=False) + "\n")
        print(len(rows), "jobs")
        return
    pack = Path(a.out) / "site" / a.name
    seqs = []
    for r in rows:
        frames = sorted((root / r["id"] / "png").glob("step_*.png"))
        if len(frames) != a.steps + 1:
            raise SystemExit(f"{r['id']}: {len(frames)} frames, expected {a.steps + 1}")
        (pack / r["id"]).mkdir(parents=True, exist_ok=True)
        names = []
        for p in frames:
            Image.open(p).convert("RGB").save(pack / r["id"] / f"{p.stem}.webp", quality=86, method=6)
            names.append(f"{r['id']}/{p.stem}.webp")
        seqs.append({"id": r["id"], "dress": r["dress"], "prompt_en": r["prompt_en"], "prompt_ne": r["prompt_ne"],
                     "prompt_used": enrich(r[f"prompt_{a.lang}"]), "prompt_language": a.lang, "seed": seed_of(r["id"], a.try_seed),
                     "steps": a.steps, "guidance": a.guidance, "width": 640, "height": 960, "frames": names})
    (pack / "sequences.json").write_text(json.dumps(
        {"model": a.model, "lora": a.lora, "note": "Frame 0 is the decoded start noise. Frame n is the decoded latent after step n. "
         "No frame is painted or blended.", "sequences": seqs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("PACKED", len(seqs), "sequences in", pack)


if __name__ == "__main__":
    main()
