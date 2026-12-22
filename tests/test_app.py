"""The setup cells and the app cell with a stand-in for the model: no GPU and no download.
These tests need the packages of requirements.txt. Without them they are skipped."""
import json
import re
import sys
import threading
import time
from pathlib import Path

import pytest

for _name in ("torch", "gradio", "diffusers", "transformers", "peft", "IPython"):
    pytest.importorskip(_name)
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from run_cells import select_cells, split_cells  # noqa: E402

CELLS = split_cells((ROOT / "nepali_dress_lora.py").read_text(encoding="utf-8"))
LORA = "pytorch_lora_weights.safetensors"


def run_cell(ns, key, change=lambda s: s):
    exec(compile(change(select_cells(CELLS, [key])[0]["source"]), key, "exec"), ns)


@pytest.fixture(scope="module")
def setup_ns(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setenv("NEPALI_PROJECT_DIR", str(tmp_path_factory.mktemp("project")))
    mp.setenv("NEPALI_FULL_PIPELINE", "0")
    mp.setenv("NEPALI_APP_ENGINE", "sd15")
    mp.setenv("MPLBACKEND", "Agg")
    ns = {"__name__": "__main__"}
    run_cell(ns, "import os, re, gc, csv")
    run_cell(ns, "# v2 helpers")
    yield ns
    mp.undo()


class FakePipe:
    """Counts how many calls run at the same time, and remembers the scheduler of each call."""
    def __init__(self):
        from types import SimpleNamespace
        self.scheduler, self.adapters, self._interrupt = SimpleNamespace(config={}), None, False
        self.running = self.most_running = 0
        self.calls = []

    def load_lora_weights(self, *a, **k):
        pass

    def get_list_adapters(self):
        return {"unet": ["original"]}

    def enable_lora(self):
        pass

    def disable_lora(self):
        self.adapters = None

    def set_adapters(self, names, adapter_weights):
        self.adapters = tuple(names)

    class text_encoder:
        disable_adapters = staticmethod(lambda: None)

    def __call__(self, prompt, num_inference_steps, height, width, callback_on_step_end=None, **k):
        from types import SimpleNamespace
        from PIL import Image
        self._interrupt = False
        self.running += 1
        self.most_running = max(self.most_running, self.running)
        before = (self.scheduler, self.adapters)
        done = 0
        for i in range(num_inference_steps):
            if self._interrupt:
                break
            time.sleep(0.002)
            done += 1
            if callback_on_step_end:
                callback_on_step_end(self, i, None, {"latents": torch.zeros(1, 4, height // 8, width // 8)})
        self.calls.append({"prompt": prompt, "steps": done, "same_state": before == (self.scheduler, self.adapters),
                           "scheduler": self.scheduler, "adapters": self.adapters})
        self.running -= 1
        return SimpleNamespace(images=[Image.new("RGB", (width, height))],
                               nsfw_content_detected=["blocked" in prompt])


@pytest.fixture(scope="module")
def app(setup_ns):
    import diffusers
    import gradio as gr
    import huggingface_hub
    mp = pytest.MonkeyPatch()
    ns, launch = dict(setup_ns), {}
    for d in ("RELEASED_V1_DIR", "RELEASED_V2_DIR"):
        ns[d].mkdir(parents=True, exist_ok=True)
        (ns[d] / LORA).write_bytes(b"weights")
        (ns[d] / "training_config.json").write_text(json.dumps({"weights_sha256": ns["sha256_file"](ns[d] / LORA)}))
    ns["load_pipeline"] = lambda adapters=(): FakePipe()
    ns["SOURCE_LANG"] = None                                      # no translator
    mp.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: "file")

    def no_download(*a, **k):
        raise OSError("no download in the tests")
    mp.setattr(diffusers.AutoencoderTiny, "from_pretrained", no_download)
    mp.setattr(diffusers.DDIMScheduler, "from_config", lambda *a, **k: "fast-scheduler")
    mp.setattr(gr.Blocks, "launch", lambda self, **k: launch.update(k))
    # keep the app objects: cut the clean-up that runs when the cell stops
    source_key = "import gradio as gr"
    run_cell(ns, source_key, lambda s: s.replace('"app_pipe", "tiny_vae", "nllb", "SCHEDULERS", "safety_checker"', "")
             .replace("if not RUN_FULL_PIPELINE:\n    raise StopNotebook", "if False:\n    raise StopNotebook")
             .replace('load_pipeline(adapters=app_adapters)', 'load_pipeline(app_adapters)'))
    ns["APP_CLOSED"].clear()
    ns["launch_args"] = launch
    yield ns
    mp.undo()


def generate(app, prompt="a woman in haku patasi", mode="Fast (8 steps)", steps=8, size="Portrait 512x768"):
    return list(app["app_generate"](prompt, app["ANY_DRESS"], "Fine-tuned v2 (ours)", 1.0, steps, 5.0, 7,
                                    app["negative_for"](None), size, mode))


def test_generate_streams_steps_then_the_slider(app):
    events = generate(app)
    status, frames, slider = app["out_status"], app["out_frames"], app["step_in"]
    texts = [e[status] for e in events if status in e]
    assert texts[0].startswith("Reading") and texts[-1].startswith("Image ready")
    assert any(t.startswith("Forming the image. Step") for t in texts)
    assert len(events[-1][frames]) == 9                           # the noise, 7 steps and the final image
    assert events[-1][slider]["value"] == 8 and events[-1][slider]["interactive"]
    noise, final = app["show_step"](events[-1][frames], 0), app["show_step"](events[-1][frames], 8)
    assert noise.size == final.size == (512, 768)
    assert len(noise.getcolors(10**6)) > 100                      # step 0 is really noise


def test_standard_mode_has_30_steps(app):
    events = generate(app, mode="Standard (30 steps)", steps=30)
    assert len(events[-1][app["out_frames"]]) == 31


def test_blocked_image_shows_no_steps(app):
    events = generate(app, prompt="blocked")
    assert events[-1][app["out_img"]] is None
    assert not any(e.get(app["out_frames"]) for e in events)


def test_calls_at_the_same_time_do_not_mix(app):
    pipe = app["app_pipe"]
    pipe.calls.clear()
    modes = ["Fast (8 steps)", "Standard (30 steps)"] * 4
    threads = [threading.Thread(target=generate, args=(app,), kwargs={"mode": m}) for m in modes]
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    assert len(pipe.calls) == 8 and pipe.most_running == 1
    assert all(c["same_state"] for c in pipe.calls)
    for c in pipe.calls:
        assert (c["scheduler"] == "fast-scheduler") == ("hyper8" in c["adapters"])


def test_a_visitor_who_leaves_frees_the_gpu(app):
    pipe = app["app_pipe"]
    pipe.calls.clear()
    g = app["generate_steps"]("Standard (30 steps)", prompt="x", seed=1, adapter=None, steps=1000, height=512, width=512)
    next(g)
    g.close()
    assert app["GPU_LOCK"].acquire(timeout=10)
    app["GPU_LOCK"].release()
    assert pipe.calls[-1]["steps"] < 1000


def test_compare_shows_all_models(app):
    events = list(app["app_compare"]("haku patasi", app["ANY_DRESS"], "Fine-tuned v2 (ours)", 1.0, 8, 5.0, 7, "",
                                     "Portrait 512x768"))
    gallery = [e[app["out_gallery"]] for e in events if app["out_gallery"] in e][-1]
    assert [label for _, label in gallery] == list(app["MODEL_CHOICES"]) and len(gallery) == 4


def test_app_is_closed_to_direct_calls(app):
    demo = app["demo"]
    assert demo.api_open is False and demo.max_size == 20 if hasattr(demo, "max_size") else demo.api_open is False
    named = {f.fn.__name__: f for f in demo.fns.values() if f.fn}
    for name in ("app_generate", "app_compare"):
        assert named[name].queue is not False and named[name].concurrency_id == "gpu"
        assert named[name].api_visibility == "private"
    assert app["launch_args"]["share"] is True and app["launch_args"]["auth"] is None     # one click for friends


def test_prompt_building(app):
    build, label = app["build_prompt"], app["APP_CATEGORIES"]["bakkhu"]["label"]
    text, negative, note = build("rato bakhu lagayeki mahila", app["ANY_DRESS"], app["negative_for"](None))
    assert "Bakkhu" in note and "wearing a bakkhu" in text
    assert build("a woman", label, "x")[1] == "x"
    text, negative, _ = build("a woman in हाकु पटासी", app["ANY_DRESS"], app["negative_for"](None))
    assert app["CATEGORIES"]["newar"]["phrase"] in text and negative.startswith("man, male")
    assert "girl" not in build("गुन्यु चोलो", app["ANY_DRESS"], "")[0]


# ---- the klein engine
class FakeKlein:
    """A stand-in for Flux2KleinPipeline. Its "decoder" makes gray pixels from the first latent channels."""
    def __init__(self):
        from types import SimpleNamespace as N
        from diffusers import Flux2KleinPipeline
        from diffusers.image_processor import VaeImageProcessor
        self.transformer = N(config=N(in_channels=128))
        self._unpatchify_latents = Flux2KleinPipeline._unpatchify_latents
        self.image_processor = VaeImageProcessor(vae_scale_factor=16)
        self.vae = N(bn=N(running_mean=torch.zeros(128), running_var=torch.ones(128)), config=N(batch_norm_eps=1e-4),
                     dtype=torch.float32, decode=lambda z, return_dict: (z[:, :3].repeat_interleave(8, 2).repeat_interleave(8, 3),))
        self.calls, self.adapters, self._interrupt = [], None, False

    def set_adapters(self, names, weights):
        self.adapters = (names, weights)

    def __call__(self, prompt, height, width, num_inference_steps, guidance_scale, latents, callback_on_step_end=None, **k):
        from types import SimpleNamespace
        from PIL import Image
        assert latents.shape == (1, 128, height // 16, width // 16) and guidance_scale == 1.0
        self._interrupt, done = False, 0
        x = latents.flatten(2).transpose(1, 2)                    # the list of patches of the real pipeline
        for i in range(num_inference_steps):
            if self._interrupt:
                break
            x, done = x * 0.5, done + 1
            if callback_on_step_end:
                callback_on_step_end(self, i, None, {"latents": x})
        self.calls.append({"prompt": prompt, "steps": done, "adapters": self.adapters})
        return SimpleNamespace(images=[Image.new("RGB", (width, height), (9, 9, 9) if "blocked" in prompt else (200, 0, 0))])


@pytest.fixture(scope="module")
def klein_setup(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setenv("NEPALI_PROJECT_DIR", str(tmp_path_factory.mktemp("klein")))
    mp.setenv("NEPALI_FULL_PIPELINE", "0")
    mp.delenv("NEPALI_APP_ENGINE", raising=False)                 # the default engine
    mp.setenv("MPLBACKEND", "Agg")
    ns = {"__name__": "__main__"}
    run_cell(ns, "import os, re, gc, csv")
    run_cell(ns, "# v2 helpers")
    yield ns
    mp.undo()


def start_klein(klein_setup, **changes):
    import gradio as gr
    ns = {**klein_setup, **changes, "SOURCE_LANG": None, "check_klein_gpu": lambda: None, "load_klein": FakeKlein}
    # the stand-in checker blocks the almost black image
    ns["load_safety_checker"] = lambda: (
        lambda images, clip_input: (images, [bool(clip_input.max() < 20)]),
        lambda im, return_tensors: __import__("types").SimpleNamespace(
            pixel_values=torch.tensor(list(im.convert("L").getdata()), dtype=torch.float32)))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gr.Blocks, "launch", lambda self, **k: None)
        run_cell(ns, "import gradio as gr", lambda s: s
                 .replace('"app_pipe", "tiny_vae", "nllb", "SCHEDULERS", "safety_checker"', "")
                 .replace("if not RUN_FULL_PIPELINE:\n    raise StopNotebook", "if False:\n    raise StopNotebook"))
    ns["APP_CLOSED"].clear()
    return ns


@pytest.fixture(scope="module")
def klein(klein_setup):
    return start_klein(klein_setup)


def generate_klein_app(app, prompt="a woman in haku patasi", size="Portrait 640x960"):
    # the hidden controls keep their start values; the engine does not read them
    return list(app["app_generate"](prompt, app["ANY_DRESS"], app["DEFAULT_MODEL"], 1.0, 30, 9.0, 7, "x", size, "4 steps"))


def test_engine_choice(klein_setup, setup_ns, monkeypatch, tmp_path):
    assert klein_setup["APP_ENGINE"] == "klein" and setup_ns["APP_ENGINE"] == "sd15"
    monkeypatch.setenv("NEPALI_APP_ENGINE", "sdxl")
    monkeypatch.setenv("NEPALI_PROJECT_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="APP_ENGINE"):
        run_cell({"__name__": "__main__"}, "import os, re, gc, csv")


def test_klein_needs_a_gpu(klein_setup, monkeypatch):
    monkeypatch.setitem(klein_setup, "DEVICE", "cpu")
    with pytest.raises(klein_setup["StopNotebook"], match="needs a GPU"):
        klein_setup["check_klein_gpu"]()


def test_quick_start_downloads_no_sd_lora_for_klein(klein_setup, setup_ns):
    for base, expected in ((klein_setup, 0), (setup_ns, 5)):
        files = []
        ns = {**base, "check_klein_gpu": lambda: None, "ensure_original_copy": lambda: None,
              "fetch_release_file": lambda path, dest: files.append(path)}
        run_cell(ns, "# Quick start: check the GPU")
        assert len(files) == expected


def test_klein_makes_5_step_pictures(klein):
    events = generate_klein_app(klein)
    frames, slider = klein["out_frames"], klein["step_in"]
    assert [e[slider]["value"] for e in events if "value" in e.get(slider, {})][-1] == 4
    assert len(events[-1][frames]) == 5 and events[-1][slider]["maximum"] == 4
    noise, final = klein["show_step"](events[-1][frames], 0), klein["show_step"](events[-1][frames], 4)
    assert noise.size == final.size == (640, 960)
    assert len(noise.getcolors(10**6)) > 100 and final.getpixel((5, 5)) == (200, 0, 0)
    assert klein["app_pipe"].calls[-1]["steps"] == 4               # not the 30 of the hidden control


def test_klein_start_noise_and_step_order(klein_setup):
    """The latents of the callback are a list of patches. The decoded step must keep the picture layout."""
    import numpy as np
    pictures = []
    klein_setup["generate_klein"](FakeKlein(), "x", 3, height=512, width=768, on_step=lambda i, im: pictures.append(im))
    assert len(pictures) == 5 and pictures[4] is None
    a, b = (np.asarray(p).astype(float) for p in pictures[:2])
    assert a.shape == (512, 768, 3) and np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.9


def test_klein_blocked_image_shows_no_steps(klein):
    events = generate_klein_app(klein, prompt="blocked")
    assert events[-1][klein["out_img"]] is None
    assert not any(e.get(klein["out_frames"]) for e in events)


def test_klein_visitor_who_leaves_frees_the_gpu(klein):
    g = klein["generate_steps"]("4 steps", prompt="x", seed=1, scale=1.0, height=512, width=768)
    next(g)
    g.close()
    assert klein["GPU_LOCK"].acquire(timeout=10)
    klein["GPU_LOCK"].release()


def test_klein_ui_hides_the_sd_controls(klein, app):
    names = ("mode_in", "cmp_btn", "model_in", "strength_in", "steps_in", "guid_in", "neg_in")
    assert not any(klein[n].visible for n in names) and all(app[n].visible for n in names)
    assert klein["size_in"].visible and klein["size_in"].value == "Portrait 640x960"
    assert list(klein["SIZES"].values()) == [(640, 960), (512, 768), (768, 768)]
    used = {f.fn.__name__ for f in klein["demo"].fns.values() if f.fn}
    assert "app_generate" in used and not used & {"app_compare", "mode_defaults", "negative_for_label"}
    assert klein["demo"].api_open is False
    assert "not perfect" in klein["APP_INTRO"] and "not real people" in klein["APP_INTRO"]


def test_klein_lora_strength(klein_setup, monkeypatch):
    monkeypatch.setitem(klein_setup, "KLEIN_LORA", "some/repo")
    ns = start_klein(klein_setup, KLEIN_LORA_SCALE=0.8)
    assert ns["strength_in"].visible and ns["strength_in"].value == 0.8
    list(ns["app_generate"]("a woman", ns["ANY_DRESS"], ns["DEFAULT_MODEL"], 0.6, 4, 1, 7, "", "Square 768x768", "4 steps"))
    assert ns["app_pipe"].calls[-1]["adapters"] == (["dress"], [0.6])


def test_klein_prompt_building(klein):
    build, texts = klein["build_prompt"], klein["GARMENT_TEXT"]
    text, negative, note = build("euti mahila haku patasi lagayeki", klein["ANY_DRESS"], "ignored")
    assert text.endswith(texts["haku_patasi"]) and negative == "" and "Haku Patasi" in note
    assert build("a woman by a river", klein["ANY_DRESS"], "")[0] == "a woman by a river"
    label = klein["APP_CATEGORIES"]["bakkhu"]["label"]
    assert build("a woman by a river", label, "")[0] == "a woman by a river. " + texts["bakkhu"] and "not trained" not in label
    text = build("a man in daura suruwal", klein["ANY_DRESS"], "")[0]
    assert text == f"a man in daura suruwal. A {klein['CATEGORIES']['daura_suruwal']['phrase']}."


def test_v2_training_categories_did_not_change(setup_ns):
    assert "bakkhu" not in setup_ns["CATEGORIES"] and len(setup_ns["CATEGORIES"]) == 10


# ---- training helpers and stages
def test_stages_need_an_explicit_opt_in(setup_ns):
    first_cells = [c["source"] for c in CELLS if c["kind"] == "code" and "full_pipeline_only(" in c["source"]]
    stages = re.findall(r'^full_pipeline_only\("(.+?)"\)', "\n".join(first_cells), re.M)
    assert stages == ["Stage 1", "Stage 2", "Stage 3", "Stage 4", "Stage 5", "Stage 6", "Stage 7a", "Stage 7b"]
    with pytest.raises(setup_ns["StopNotebook"], match="RUN_FULL_PIPELINE = True"):
        setup_ns["full_pipeline_only"]("Stage 5")


def test_stopping_the_app_stops_the_notebook(app):
    source = select_cells(CELLS, ["import gradio as gr"])[0]["source"]
    assert source.rstrip().splitlines()[-2] == "if not RUN_FULL_PIPELINE:"
    e = app["StopNotebook"]("short text")
    assert e._render_traceback_() == ["short text"]


def test_release_files_have_the_right_hashes(setup_ns):
    for path, sha in setup_ns["RELEASE_SHA256"].items():
        assert setup_ns["sha256_file"](ROOT / path) == sha, path
    assert re.search(r"/[0-9a-f]{40}$", setup_ns["RELEASE_URL"])


def test_wrong_download_is_refused(setup_ns, tmp_path, monkeypatch):
    monkeypatch.setattr(setup_ns["urllib"].request, "urlretrieve", lambda url, p: Path(p).write_bytes(b"bad"))
    with pytest.raises(RuntimeError, match="SHA-256"):
        setup_ns["fetch_release_file"]("results/v2/haku_review.csv", tmp_path / "x.csv")
    assert not list(tmp_path.iterdir())


def test_own_lora_comes_before_the_released_one(setup_ns, tmp_path):
    own, released = tmp_path / "own", tmp_path / "released"
    for d in (own, released):
        d.mkdir()
        (d / LORA).write_bytes(d.name.encode())
        (d / "training_config.json").write_text(json.dumps({"weights_sha256": setup_ns["sha256_file"](d / LORA)}))
    first = setup_ns["first_complete_lora"]
    assert first(own, released) == own
    (own / LORA).write_bytes(b"half written")
    assert first(own, released) == released
    setup_ns["keep_previous_lora"](own)
    assert not (own / LORA).exists() and len(list((own / "previous").glob("*/" + LORA))) == 1


def test_optimizer_step_reports_a_skipped_update(setup_ns):
    p = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.SGD([p], lr=0.1)
    scaler = torch.amp.GradScaler("cpu", init_scale=8.0)
    scaler.scale((p * float("inf")).sum()).backward()
    assert setup_ns["optimizer_step"](scaler, opt, [p]) is False and torch.equal(p.data, torch.ones(2))
    scaler.scale(p.sum()).backward()
    assert setup_ns["optimizer_step"](scaler, opt, [p]) is True and not torch.equal(p.data, torch.ones(2))


def test_free_gpu_and_freeze_leave_no_reference(setup_ns):
    import gc
    import weakref
    ns = setup_ns
    ns["unet"] = torch.nn.Linear(2, 2)
    ref = weakref.ref(ns["unet"])
    exec("freeze(unet)", ns)
    assert not ns["unet"].weight.requires_grad
    ns["free_gpu"]("unet")
    gc.collect()
    assert ref() is None


def test_rng_state_round_trip(setup_ns):
    import random
    import numpy as np
    draw = lambda: (random.random(), np.random.rand(), torch.rand(1).item())
    state = setup_ns["rng_state"]()
    first = draw()
    setup_ns["set_rng_state"](state)
    assert draw() == first


def test_sampler_works_in_a_dataloader(setup_ns):
    S = setup_ns["ResumableSampler"]
    s = S(6, 1)
    it = iter(torch.utils.data.DataLoader(list(range(6)), batch_size=1, sampler=s, num_workers=0, drop_last=True))
    a = [next(it).item() for _ in range(8)]
    assert s.drawn == 8 and sorted(a[:6]) == list(range(6))
    it2 = iter(torch.utils.data.DataLoader(list(range(6)), batch_size=1, sampler=S(6, 1, drawn=4)))
    assert [next(it2).item() for _ in range(4)] == a[4:]


def test_images_are_made_again_when_the_prompt_changes(setup_ns, tmp_path):
    from PIL import Image
    ns, made = setup_ns, []
    old = {k: ns[k] for k in ("load_pipeline", "generate_image")}
    ns["load_pipeline"] = lambda adapters: object()
    ns["generate_image"] = lambda pipe, prompt, seed, adapter=None: (made.append(prompt) or Image.new("RGB", (8, 8)), False)
    lora = tmp_path / "lora"
    lora.mkdir()
    (lora / LORA).write_bytes(b"1")
    run = lambda prompt: ns["generate_or_reuse"]([{"prompt": prompt, "seed": 1, "adapter": "a",
                                                   "path": str(tmp_path / "x.png")}], [("a", lora)])
    try:
        run("one"), run("one"), run("two")
        assert made == ["one", "two"]
        (lora / LORA).write_bytes(b"2")
        run("two")
        assert made == ["one", "two", "two"]
    finally:
        ns.update(old)


def test_requirements_match_the_notebook():
    line = re.search(r"^# %pip install -q (.+)$", (ROOT / "nepali_dress_lora.py").read_text(encoding="utf-8"), re.M)[1]
    pins = (ROOT / "requirements.txt").read_text().split("# Colab has these")[0]
    assert line.split() == [x for x in pins.splitlines() if x and not x.startswith("#")]
    assert all(re.fullmatch(r"[\w-]+==[\w.]+", x) for x in line.split())
