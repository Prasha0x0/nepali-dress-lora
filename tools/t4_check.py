"""Release check of the app on a real Colab T4: the parts that the tests replace with stand-ins.

usage, in a Colab T4 runtime, from the repo folder:
  1. run the Setup 1 line of the notebook (%pip install ...)
  2. python tools/t4_check.py            (about 15 minutes; it downloads about 26 GB to a new cache folder)
     python tools/t4_check.py --warm     (uses the normal Hugging Face cache: a repeat without the downloads)
     python tools/t4_check.py --share    (also opens a gradio.live link, as in the notebook)

It runs the code cells of the notebook file in one process, without any login: the klein app, a stop, then the SD 1.5
app in the same process. For each engine it makes images from an English and a Nepali prompt. It prints the times, the
peak memory and "T4_CHECK_DONE". A failed check stops the script with an error.
"""
import argparse
import json
import os
import resource
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGLISH = "A young woman in a blue bakkhu with a white blouse, in front of a snowy mountain, morning light"
NEPALI = "गुन्यु चोलो लगाएकी महिला नदी किनारमा उभिएकी, बिहानको घाम"
GIB = 2 ** 30
report = {}


def cell(ns, first_line):
    """Run the code cell of the .ipynb file that starts with this text."""
    book = json.loads((ROOT / "nepali_dress_lora.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]
    source, = [c for c in code if c.lstrip().startswith(first_line)]
    exec(compile(source, first_line, "exec"), ns)


def make(ns, prompt, size, mode):
    """One image through the function of the Generate button. Returns the seconds to the image and to the slider."""
    _, steps, guidance = ns["MODES"][mode]
    start, image_at, last = time.time(), None, {}
    for event in ns["app_generate"](prompt, ns["ANY_DRESS"], ns["DEFAULT_MODEL"], ns["DEFAULT_STRENGTH"], steps, guidance, 7,
                                    ns["negative_for"](None), size, mode):
        last.update(event)
        if str(event.get(ns["out_status"], "")).startswith("Image ready") and image_at is None:
            image_at = time.time() - start
    assert image_at, last.get(ns["out_status"])
    assert len(last[ns["out_frames"]]) == steps + 1
    print(f"  {size}, {mode}: {last[ns['out_status']]}\n  prompt: {last[ns['out_prompt']]}", flush=True)
    return {"image_s": round(image_at, 1), "slider_s": round(time.time() - start - image_at, 1)}


def run_engine(ns, engine, share):
    import torch
    import gradio as gr
    real_launch, out, start = gr.Blocks.launch, {}, time.time()
    os.environ["NEPALI_APP_ENGINE"] = engine

    def launch(self, **k):
        real_launch(self, **{**k, "share": share, "debug": False, "prevent_thread_lock": True})
        out["app_open_s"] = round(time.time() - start)
        size, modes = list(ns["SIZES"])[0], list(ns["MODES"])            # the largest portrait size
        out["english"] = {m: make(ns, ENGLISH, size, m) for m in modes}
        assert ns["translator_ready"].wait(1200) and not ns["translator_error"], ns["translator_error"]
        out["translator_ready_s"] = round(time.time() - start)
        out["nepali"] = {m: make(ns, NEPALI, size, m) for m in modes}
        out["other_sizes"] = {s: make(ns, ENGLISH, s, modes[0]) for s in list(ns["SIZES"])[1:]}

    out["gpu_free_at_start_gib"] = round(torch.cuda.mem_get_info(0)[0] / GIB, 2)      # check_klein_gpu asks for 13.5
    torch.cuda.reset_peak_memory_stats()
    gr.Blocks.launch = launch
    try:
        cell(ns, "import os, re, gc, csv")
        cell(ns, "# v2 helpers")
        cell(ns, "# Quick start")
        cell(ns, "import gradio as gr")
    except Exception as e:
        if type(e).__name__ != "StopNotebook" or "The app is stopped" not in str(e):
            raise
    finally:
        gr.Blocks.launch = real_launch
    out["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / GIB, 2)
    out["peak_gpu_reserved_gib"] = round(torch.cuda.max_memory_reserved() / GIB, 2)
    out["gpu_after_stop_gib"] = round(torch.cuda.memory_allocated() / GIB, 2)
    out["peak_ram_gib_since_start"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)
    report[engine] = out
    print(json.dumps({engine: out}, indent=1), flush=True)
    assert out["gpu_after_stop_gib"] < 0.5, "the app did not free the GPU"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm", action="store_true")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "NEPALI_FULL_PIPELINE"):
        os.environ.pop(name, None)
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", MPLBACKEND="Agg",
                      NEPALI_PROJECT_DIR=tempfile.mkdtemp(prefix="t4_check_project_"))
    if not a.warm:
        os.environ["HF_HOME"] = tempfile.mkdtemp(prefix="t4_check_cache_")
    wanted = dict(x.split("==") for x in (ROOT / "requirements.txt").read_text().split() if "==" in x)
    report["versions"] = {n: (version(n), w) for n, w in wanted.items() if version(n).split("+")[0] != w}
    print("python", sys.version.split()[0], "| torch", version("torch"), "| torchvision", version("torchvision"))
    print("other versions than requirements.txt (installed, pinned):", report["versions"] or "none", flush=True)
    ns = {"__name__": "__main__"}
    for engine in ("klein", "sd15"):
        run_engine(ns, engine, a.share)
    print("T4_CHECK_DONE", json.dumps(report))


if __name__ == "__main__":
    main()
