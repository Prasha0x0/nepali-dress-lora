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


def run_app_cell(ns, during=lambda: None):
    """Run the app cell with a stand-in for launch. The cell frees its objects when it ends, so the stand-in keeps a copy
    of them for the tests. during(): called while the app "runs". Returns the names that exist after the cell ended."""
    import gradio as gr
    kept = {}

    def launch(self, **k):
        during()
        kept.update(ns, launch_args=k)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gr.Blocks, "launch", launch)
        with pytest.raises(ns["StopNotebook"], match="The app is stopped"):
            run_cell(ns, "import gradio as gr")
    after = set(ns)
    ns.update(kept)
    ns["APP_CLOSED"].clear()
    return after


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
        self.at_step = lambda i: None
        self.tokenizer = lambda text: SimpleNamespace(input_ids=[0, *text.split(), 0])     # one token for each word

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
            self.at_step(i)
            done += 1
            if callback_on_step_end:
                callback_on_step_end(self, i, None, {"latents": torch.zeros(1, 4, height // 8, width // 8)})
        self.calls.append({"prompt": prompt, "steps": done, "same_state": before == (self.scheduler, self.adapters),
                           "scheduler": self.scheduler, "adapters": self.adapters})
        self.running -= 1
        return SimpleNamespace(images=[Image.new("RGB", (width, height))],
                               nsfw_content_detected=["blocked" in prompt])


def prepare_sd15(ns, mp):
    """The stand-ins for the SD 1.5 engine."""
    import diffusers
    import huggingface_hub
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


@pytest.fixture(scope="module")
def app(setup_ns):
    ns = dict(setup_ns)
    with pytest.MonkeyPatch.context() as mp:
        prepare_sd15(ns, mp)
        run_app_cell(ns)
        yield ns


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
    assert app["CATEGORIES"]["newar"]["phrase"] in text and negative.startswith("child, teenager, man, male")
    assert text.startswith("a photo of an adult ")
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

    class tokenizer:                                              # one token for each word, and 12 of the chat template
        def __call__(self, text):
            return __import__("types").SimpleNamespace(input_ids=text.split())

        def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
            assert add_generation_prompt and not enable_thinking and not tokenize       # as the pipeline does it
            return "<chat> " * 12 + messages[0]["content"]
    tokenizer = tokenizer()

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


def dark_image_checker():
    """A stand-in for the safety checker: it blocks an almost black image."""
    return (lambda images, clip_input: (images, [bool(clip_input.max() < 20)]),
            lambda im, return_tensors: __import__("types").SimpleNamespace(
                pixel_values=torch.tensor(list(im.convert("L").getdata()), dtype=torch.float32)))


KLEIN_STAND_INS = {"SOURCE_LANG": None, "check_klein_gpu": lambda: None, "load_klein": FakeKlein,
                   "load_safety_checker": dark_image_checker}


def start_klein(klein_setup, **changes):
    ns = {**klein_setup, **KLEIN_STAND_INS, **changes}
    run_app_cell(ns)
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


def test_klein_lora_strength(klein_setup, monkeypatch, tmp_path):
    (tmp_path / LORA).write_bytes(b"weights")
    monkeypatch.setitem(klein_setup, "KLEIN_LORA", str(tmp_path))
    assert klein_setup["check_klein_lora"]() == {}                # a setting that the real loader accepts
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


def test_stopping_the_app_stops_the_notebook(app, klein_setup):
    e = app["StopNotebook"]("short text")
    assert e._render_traceback_() == ["short text"]
    # "Run all" must not go on to the training, also with the switch for the full pipeline
    for switch in (False, True):
        start_klein(klein_setup, RUN_FULL_PIPELINE=switch)        # run_app_cell checks the StopNotebook


# ---- faults that a review of the klein app found
@pytest.fixture
def fresh(tmp_path, monkeypatch):
    """fresh(engine): the setup cells in one new namespace, as in a notebook. A second call keeps the namespace."""
    ns = {"__name__": "__main__"}
    monkeypatch.setenv("NEPALI_PROJECT_DIR", str(tmp_path / "project"))
    monkeypatch.setenv("NEPALI_FULL_PIPELINE", "0")
    monkeypatch.setenv("MPLBACKEND", "Agg")

    def setup(engine="klein"):
        monkeypatch.setenv("NEPALI_APP_ENGINE", engine)
        run_cell(ns, "import os, re, gc, csv")
        run_cell(ns, "# v2 helpers")
        if engine == "klein":
            ns.update(KLEIN_STAND_INS)
        else:
            prepare_sd15(ns, monkeypatch)
        return ns
    return setup


HEAVY = {"app_pipe", "tiny_vae", "translator", "SCHEDULERS", "safety_checker", "demo"}


def until(condition, seconds=10):
    end = time.time() + seconds
    while not condition():
        assert time.time() < end, "timeout"
        time.sleep(0.01)


def test_the_engine_can_change_in_one_session(fresh):
    for engine, pipe in (("klein", FakeKlein), ("sd15", FakePipe), ("klein", FakeKlein)):
        ns = fresh(engine)
        after = run_app_cell(ns, during=lambda: ns.update(seen=type(ns["app_pipe"])))
        assert ns["seen"] is pipe and not after & HEAVY


@pytest.mark.parametrize("where", ["load_klein", "load_safety_checker"])
def test_a_failed_start_frees_the_gpu(fresh, where):
    """IPython keeps the last exception, and its traceback keeps the local variables of the loader."""
    import gc
    import weakref
    ns, refs = fresh(), []

    def pipe():
        model = torch.nn.Linear(2, 2)
        refs.append(weakref.ref(model))
        if where == "load_klein":
            raise OSError("the download failed")
        return model

    def checker():
        raise OSError("the download failed")
    ns.update(load_klein=pipe, load_safety_checker=checker)
    with pytest.raises(OSError, match="the download failed") as kept:
        run_cell(ns, "import gradio as gr")
    gc.collect()
    assert refs[0]() is None and not HEAVY & set(ns) and kept.value is not None


def test_the_old_app_is_freed_before_the_gpu_check(fresh):
    ns, seen = fresh(), []
    run_app_cell(ns)                                              # keeps the objects: an app that was not freed
    ns["check_klein_gpu"] = lambda: seen.append(HEAVY & set(ns))
    run_app_cell(ns)
    assert seen == [set()]


def test_klein_needs_free_gpu_memory(klein_setup, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setitem(klein_setup, "DEVICE", "cuda")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(total_memory=14.56 * 2**30))
    free = [6 * 2**30, 0]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: free)
    with pytest.raises(klein_setup["StopNotebook"], match="6.0 GB is free"):
        klein_setup["check_klein_gpu"]()
    free[0] = 14.4 * 2**30                                        # an empty T4
    klein_setup["check_klein_gpu"]()


class FakeTranslator:
    def eval(self):
        return self

    def to(self, device):
        return self


def translator(ns, monkeypatch, tokenizer=lambda *a, **k: None, download=lambda *a, **k: "folder", load=FakeTranslator):
    import huggingface_hub
    import transformers
    ns["SOURCE_LANG"] = "npi_Deva"
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setattr(transformers.M2M100ForConditionalGeneration, "from_pretrained", lambda *a, **k: load())


@pytest.mark.parametrize("part", ["tokenizer", "download"])
def test_english_works_without_the_translator(fresh, monkeypatch, part):
    import gradio as gr
    ns = fresh()

    def fail(*a, **k):
        raise OSError("no connection")
    translator(ns, monkeypatch, **{part: fail})
    run_app_cell(ns, during=lambda: until(ns["translator_ready"].is_set))
    assert ns["build_prompt"]("a red temple", ns["ANY_DRESS"], "")[0] == "a red temple"
    assert "wearing bakkhu" in ns["build_prompt"]("bakkhu lagayeki mahila", ns["ANY_DRESS"], "")[0]
    with pytest.raises(gr.Error, match="did not load"):
        ns["build_prompt"]("रातो मन्दिर", ns["ANY_DRESS"], "")
    assert ns["translator_error"] and all(isinstance(e, str) for e in ns["translator_error"])   # no exception: it keeps
    # a half loaded model in memory


@pytest.mark.parametrize("engine", ["klein", "sd15"])
def test_an_old_translator_never_enters_a_new_app(fresh, monkeypatch, engine):
    ns, go, loaded = fresh(engine), threading.Event(), []
    translator(ns, monkeypatch, download=lambda *a, **k: go.wait(10), load=lambda: loaded.append(1) or FakeTranslator())
    threads = set(threading.enumerate())
    run_cell_stopped(ns)                                          # stopped during the download
    old = [t for t in set(threading.enumerate()) - threads if t.is_alive()]
    ns = fresh("klein")
    run_app_cell(ns)                                              # a new app, without a translator
    ns.pop("translator", None)
    go.set()
    [t.join(10) for t in old]
    assert old and "translator" not in ns and not loaded


@pytest.mark.parametrize("engine", ["klein", "sd15"])
def test_a_stop_waits_for_the_translator_load(fresh, monkeypatch, engine):
    ns, loading, go = fresh(engine), threading.Event(), threading.Event()

    def load():
        loading.set()
        go.wait(10)
        return FakeTranslator()
    translator(ns, monkeypatch, load=load)
    stop = threading.Thread(target=run_cell_stopped, args=(ns, lambda: loading.wait(10)))
    stop.start()
    until(lambda: loading.is_set() and "APP_CLOSED" in ns and ns["APP_CLOSED"].is_set())
    stop.join(0.3)
    waits = stop.is_alive()
    go.set()
    stop.join(10)
    assert waits and not stop.is_alive() and not HEAVY & set(ns)


def run_cell_stopped(ns, during=lambda: None):
    """The app cell as it is, up to its end: nothing is kept."""
    import gradio as gr
    old, gr.Blocks.launch = gr.Blocks.launch, lambda self, **k: during()
    try:
        run_cell(ns, "import gradio as gr")
    except ns["StopNotebook"]:
        pass
    finally:
        gr.Blocks.launch = old


def test_nepali_prompt_does_not_block_the_queue(klein, monkeypatch):
    """The translator is still loading: the visitor gets a message at once, and the next visitor can start."""
    import gradio as gr
    monkeypatch.setitem(klein, "SOURCE_LANG", "npi_Deva")
    monkeypatch.setitem(klein, "translator_ready", threading.Event())
    status, begin, seen = klein["out_status"], time.time(), []
    with pytest.raises(gr.Error, match="still loading"):
        for e in klein["app_generate"]("रातो मन्दिर", klein["ANY_DRESS"], klein["DEFAULT_MODEL"], 1.0, 4, 1, 7, "",
                                       "Square 768x768", "4 steps"):
            seen.append(e.get(status))
    assert time.time() - begin < 5 and "still loading" in seen[-1]


def ask_klein(app, prompt):
    return app["app_generate"](prompt, app["ANY_DRESS"], app["DEFAULT_MODEL"], 1.0, 4, 1, 7, "", "Square 768x768", "4 steps")


@pytest.mark.parametrize("steps", [1, 2])
def test_a_paused_request_never_enters_the_next_run(klein, monkeypatch, steps):
    """The app stops while a request waits at one of its status messages. The names then belong to the next run."""
    monkeypatch.setitem(klein, "APP_CLOSED", threading.Event())
    request = ask_klein(klein, "a woman in haku patasi")
    for _ in range(steps):
        next(request)
    klein["APP_CLOSED"].set()
    monkeypatch.setitem(klein, "APP_CLOSED", threading.Event())
    monkeypatch.setitem(klein, "generate_steps", lambda *a, **k: pytest.fail("an old request makes an image in the new run"))
    with pytest.raises(StopIteration):
        next(request)


def test_a_paused_error_keeps_no_translator(klein, gemma, monkeypatch):
    import gc
    import weakref
    monkeypatch.setitem(klein, "SOURCE_LANG", "npi_Deva")
    klein["translator_ready"].set()
    monkeypatch.setitem(klein, "translator", gemma("no second line"))
    ref, request = weakref.ref(klein["translator"]), ask_klein(klein, "रातो मन्दिर")
    next(request)
    assert "different way" in next(request)[klein["out_status"]]
    klein.pop("translator")                       # not monkeypatch.delitem: it keeps the object for its undo
    gc.collect()
    assert ref() is None


def test_the_cpu_translator_stops_with_its_app(klein, monkeypatch):
    import gradio as gr
    import transformers
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: None)
    monkeypatch.setattr(transformers.M2M100ForConditionalGeneration, "from_pretrained", lambda *a, **k: FakeTranslator())
    monkeypatch.setitem(klein, "SOURCE_LANG", "npi_Deva")
    closed = threading.Event()
    translate = klein["NllbTranslator"]("folder", threading.Lock(), closed)
    closed.set()
    with pytest.raises(gr.Error, match="stopped"):
        translate("रातो मन्दिर")


class LetterTokenizer:
    """One token for each character, one for each byte, and one for the word "photo" that the small vocabulary does not have."""
    WORD, BYTES = 9999, 20000

    def __call__(self, text, **k):
        out = []
        for i, part in enumerate(text.split("photo")):
            out += ([self.WORD] if i else []) + [ord(c) for c in part]
        return {"input_ids": out}

    def convert_ids_to_tokens(self, ids):
        one = lambda i: "photo" if i == self.WORD else f"<0x{i - self.BYTES:02X}>" if i >= self.BYTES else chr(i)
        return one(ids) if isinstance(ids, int) else [one(i) for i in ids]

    def apply_chat_template(self, messages, **k):
        return messages[-1]["content"]

    def decode(self, ids, **k):
        return "".join(self.convert_ids_to_tokens(ids))


class GemmaStandIn(torch.nn.Module):
    """Answers with fixed text, and keeps the device of its parts at that moment."""
    def __init__(self, answer, rows):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens_per_layer = torch.nn.Embedding(4, 2)
        self.table = [self.model.embed_tokens_per_layer.weight]
        self.answer, self.rows, self.moves, self.asked, self.lock = answer, rows, [], None, None

    def to(self, device):
        self.moves.append(device)
        return self

    def generate(self, input_ids, **k):
        assert self.moves[-1] == "cuda" and self.lock.locked()
        self.asked = input_ids[0].tolist()
        return torch.tensor([self.asked + [self.rows[ord(c)] for c in self.answer]])


@pytest.fixture
def gemma(klein, monkeypatch, tmp_path):
    """The translator of the app with a stand-in for the model and the tokenizer. The word list is the released one."""
    import transformers
    letters = [10, *range(32, 127), *range(0x900, 0x980), 0x200c, 0x200d, *range(LetterTokenizer.BYTES, LetterTokenizer.BYTES + 256)]
    rows = {t: i for i, t in enumerate(letters)}
    (tmp_path / "token_ids.json").write_text(json.dumps(letters))
    (tmp_path / "prompt.json").write_text((ROOT / "training" / "translator_prompt.json").read_text(encoding="utf-8"), encoding="utf-8")
    real_tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda data, device=None, **k: real_tensor(data, **k))     # no GPU here
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: LetterTokenizer())

    def make(answer="Nepali: क\nEnglish: a red temple"):
        model = GemmaStandIn(answer, rows)
        monkeypatch.setattr(transformers.Gemma4ForCausalLM, "from_pretrained", lambda *a, **k: model)
        model.lock = threading.Lock()
        return klein["GemmaTranslator"](tmp_path, model.lock, threading.Event())
    return make


def test_the_translator_visits_the_gpu_for_one_prompt(gemma):
    t = gemma()
    asked = "rato mandir ko photo"
    assert t(asked) == "a red temple"
    assert t.model.moves == ["cuda", "cpu"] and not t.lock.locked()
    sent = "".join(chr(t.ids[i]) for i in t.model.asked)          # "photo" has no token there: it is written with letters
    assert sent.startswith(asked + "\n\nWord list: ") and "mandir ko" not in sent.split("Word list: ")[1]
    table = t.model.table[0]                                      # the large table stays in normal memory: .to() does not see it
    assert not any(p is table for p in t.model.parameters())
    assert torch.equal(t.model.model.embed_tokens_per_layer(torch.arange(4)), table)


def test_a_character_without_a_piece_is_written_with_its_bytes(gemma):
    t = gemma()
    pieces = t.tok.convert_ids_to_tokens([t.ids[i] for i in t.encode("café")])
    assert pieces == ["c", "a", "f", "<0xC3>", "<0xA9>"]


def test_the_translator_leaves_the_gpu_after_an_error(gemma):
    t = gemma()

    def fail(**k):
        raise torch.cuda.OutOfMemoryError("full")
    t.model.generate = fail
    with pytest.raises(torch.cuda.OutOfMemoryError):
        t("rato mandir")
    assert t.model.moves == ["cuda", "cpu"] and not t.lock.locked()


@pytest.mark.parametrize("answer", ["", "Nepali: रातो मन्दिर", "Nepali: क\nEnglish: ", "Nepali: क\nEnglish: क ख"])
def test_a_broken_translation_gives_a_message(gemma, answer):
    import gradio as gr
    with pytest.raises(gr.Error, match="different way"):
        gemma(answer)("रातो मन्दिर")


def test_a_word_left_in_devanagari_gets_its_meaning(gemma):
    assert gemma("Nepali: क\nEnglish: an old मन्दिर, soft light")("पुरानो मन्दिर") == "an old temple, soft light"


def test_a_closed_app_translates_nothing(gemma):
    import gradio as gr
    t = gemma()
    t.closed.set()
    with pytest.raises(gr.Error, match="stopped"):
        t("रातो मन्दिर")
    assert not t.model.moves


def test_the_word_list_finds_spellings_and_endings(gemma):
    words = lambda text: dict(line.split(" = ") for line in gemma().word_list(text))
    assert "umbrella" in words("chhata").get("chhata", "") and "umbrella" in words("भिजेको छाता")["छाता"]
    assert "marigold" in " ".join(words("sayapatri tipdai").values()) and "picking" in words("sayapatri tipdai")["tipdai"]
    assert not gemma().word_list("a portrait of a woman in soft light near the window, high detail")


def test_the_translator_gets_the_whole_prompt(klein, gemma):
    calls = []

    def whole(text):
        calls.append(text)
        return "a grandmother near a temple"
    whole.word_list = gemma().word_list
    to_en = klein["prompt_to_english"]
    assert to_en("gunyu cholo lagayeki hajuraama mandir najikai", whole) == "a grandmother near a temple, gunyu cholo"
    assert calls == ["gunyu cholo lagayeki hajuraama mandir najikai"]
    for english in ("A young woman in Haku Patasi, white background", "a portrait of my Ma in Patan", "a woman in a red bakkhu",
                    "keta salmon in a river", "A portrait of Ma at Le Mans", "Nilo in a red coat", "Jantar Mantar in Delhi"):
        assert to_en(english, whole) == klein["canonical_names"](english, []) and len(calls) == 1, english
    for n, nepali in enumerate(("haku patasi ma kumale didi, overhead shot", "haku patasi, chhata", "a woman with a chhata in the rain"), 2):
        to_en(nepali, whole)                                      # no Nepali verb: the word list knows a word
        assert len(calls) == n, nepali


class ColourKlein(FakeKlein):
    """Each decoded picture has one colour: 100 for the noise, then 110, 120 and 130."""
    def __init__(self):
        super().__init__()
        shades = iter(range(100, 200, 10))

        def decode(z, return_dict):
            return (torch.full((1, 3, z.shape[2] * 8, z.shape[3] * 8), next(shades) / 127.5 - 1),)
        self.vae.decode = decode


def test_a_blocked_step_is_never_visible(klein_setup):
    app = start_klein(klein_setup, load_klein=ColourKlein)
    level = lambda im: im.convert("L").getpixel((5, 5))
    app["is_unsafe"] = lambda im: abs(level(im) - 120) < 4        # step 2 only; the final image is accepted
    events = generate_klein_app(app)
    frames = events[-1][app["out_frames"]]
    shown = [level(app["show_step"](frames, n)) for n in range(5)]
    assert [round(x, -1) for x in shown[:4]] == [100, 110, 110, 130]
    live = [level(e[app["out_img"]]) for e in events if e.get(app["out_img"])]
    assert not any(abs(x - 120) < 4 for x in live + shown)
    assert events[-1][app["out_status"]].startswith("Image ready") and "hid some" in events[-1][app["out_status"]]


def test_the_checker_sees_the_pictures_of_the_slider(app, monkeypatch):
    """SD 1.5: the slider uses another decoder (TAESD) than the live view, so a check of the live view is not enough."""
    from types import SimpleNamespace as N
    checker, features = dark_image_checker()

    def decode(x):                                                # black for step 3, else light
        steps = torch.arange(len(x)) + decode.done
        decode.done += len(x)
        light = torch.where(steps == 3, -1.0, 0.6).view(-1, 1, 1, 1)
        return N(sample=light.expand(len(x), 3, x.shape[2] * 8, x.shape[3] * 8))
    decode.done = 0
    for name, value in (("tiny_vae", N(decode=decode)), ("safety_checker", checker), ("safety_features", features)):
        monkeypatch.setitem(app, name, value)
    monkeypatch.setitem(app, "is_unsafe", lambda im, real=app["is_unsafe"]: im.size == (512, 768) and real(im))
    monkeypatch.setattr(app["app_pipe"], "at_step", lambda i: None)
    latents = [torch.zeros(1, 4, 96, 64)] * 9
    from PIL import Image
    frames, hidden = app["step_frames"](latents, Image.new("RGB", (512, 768), "white"))
    assert len(frames) == 9 and hidden == 1
    assert all(app["show_step"](frames, n).convert("L").getpixel((9, 9)) > 100 for n in range(9))


def new_thread(start):
    """The worker thread that start() creates."""
    before = set(threading.enumerate())
    result = start()
    return result, next(t for t in set(threading.enumerate()) - before)


@pytest.mark.parametrize("engine", ["klein", "app"])
def test_a_visitor_who_leaves_while_waiting_starts_nothing(engine, request):
    app = request.getfixturevalue(engine)
    app["app_pipe"].calls.clear()
    g = app["generate_steps"](app["DEFAULT_MODE"], prompt="x", seed=1, adapter=None, scale=1.0, steps=8, height=512, width=512)
    with app["GPU_LOCK"]:
        first, worker = new_thread(lambda: next(g))
        assert first == ("wait",)
        g.close()
    worker.join(10)
    assert not worker.is_alive() and app["app_pipe"].calls == []


def test_a_visitor_who_leaves_stops_the_image_at_the_next_step(app, monkeypatch):
    left = threading.Event()
    monkeypatch.setattr(app["app_pipe"], "at_step", lambda i: left.wait(10))
    g = app["generate_steps"]("Standard (30 steps)", prompt="x", seed=1, adapter=None, steps=30, height=512, width=512)
    first, worker = new_thread(lambda: next(g))
    assert first[:2] == ("step", 0)
    g.close()
    left.set()
    worker.join(10)
    assert app["app_pipe"].calls[-1]["steps"] == 1


def test_no_image_after_a_stop_at_step_0(klein, app):
    for ns, call in ((klein, lambda ns, f: ns["generate_klein"](ns["app_pipe"], "x", 1, on_step=f)),
                     (app, lambda ns, f: ns["generate_image"](ns["app_pipe"], "x", 1, on_step=f))):
        ns["app_pipe"].calls.clear()
        with pytest.raises(ns["ImageStopped"]):
            call(ns, lambda i, x: False)
        assert ns["app_pipe"].calls == []


def test_a_wrong_lora_setting_is_found_before_the_download(klein_setup, monkeypatch, tmp_path):
    import huggingface_hub
    import transformers

    def download(*a, **k):
        raise AssertionError("the 17 GB download started")
    monkeypatch.setattr(transformers.Qwen3ForCausalLM, "from_pretrained", download)
    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda repo, **k: files)
    files, commit = ["README.md"], "0123456789" * 4
    for lora, revision, message in ((tmp_path / "not_made_yet", None, "not a folder"), (tmp_path, None, "no .safetensors"),
                                    ("some/repo", None, "KLEIN_LORA_REVISION"), ("some/repo", "main", "commit hash"),
                                    ("some/repo", commit, "no .safetensors")):
        monkeypatch.setitem(klein_setup, "KLEIN_LORA", lora)
        monkeypatch.setitem(klein_setup, "KLEIN_LORA_REVISION", revision)
        with pytest.raises(RuntimeError, match=message):
            klein_setup["load_klein"]()
    files.append(LORA)                                            # a good setting: the loader goes on
    with pytest.raises(AssertionError, match="download started"):
        klein_setup["load_klein"]()


@pytest.mark.parametrize("engine", ["klein", "app"])
def test_the_shown_prompt_is_the_prompt_of_the_model(engine, request):
    app = request.getfixturevalue(engine)
    make = generate_klein_app if engine == "klein" else generate
    for prompt, cut in (("a woman in haku patasi", False), ("a woman in haku patasi " + "by a red wall " * 40, True)):
        if engine == "klein" and cut:                             # 600 letters are not enough for 512 tokens of this stand-in
            app["MAX_PROMPT_TOKENS"], old = 180, app["MAX_PROMPT_TOKENS"]
        try:
            events = make(app, prompt=prompt)
            shown = [e[app["out_prompt"]] for e in events if app["out_prompt"] in e][-1]
            assert app["prompt_tokens"](shown) <= app["MAX_PROMPT_TOKENS"]
        finally:
            if engine == "klein" and cut:
                app["MAX_PROMPT_TOKENS"] = old
        assert shown == app["app_pipe"].calls[-1]["prompt"] and "[" not in shown
        status = events[-1][app["out_status"]]
        assert "Haku Patasi" in status and ("too long" in status) == cut
        if engine == "klein":
            assert shown.startswith("a woman in haku patasi") and shown.endswith(app["GARMENT_TEXT"]["haku_patasi"])


def test_two_dresses_need_a_choice(klein, app):
    import gradio as gr
    for ns in (klein, app):
        with pytest.raises(gr.Error, match="more than one dress") as e:
            ns["build_prompt"]("a woman in a bakkhu beside a woman in haku patasi", ns["ANY_DRESS"], "")
        assert all(ns["APP_CATEGORIES"][c]["label"] in str(e.value) for c in ("newar", "bakkhu"))
    label = klein["APP_CATEGORIES"]["bakkhu"]["label"]
    text = klein["build_prompt"]("a woman in a bakkhu beside a woman in haku patasi", label, "")[0]
    assert text.endswith(klein["GARMENT_TEXT"]["bakkhu"]) and klein["GARMENT_TEXT"]["haku_patasi"] not in text


def test_chaubandi_cholo_keeps_its_own_phrase(klein):
    info = klein["APP_CATEGORIES"]["chaubandi_cholo"]
    for prompt, label in (("a woman by a river", info["label"]), ("a woman in a chaubandi cholo", klein["ANY_DRESS"])):
        text = klein["build_prompt"](prompt, label, "")[0]
        assert text == f"{prompt}. A {info['phrase']}."


def test_an_empty_prompt_is_refused(klein):
    import gradio as gr
    for prompt in ("", "  ", None, "...", "dekhiyos"):            # "dekhiyos" (let it be seen) has no English word
        with pytest.raises(gr.Error, match="describe the image"):
            klein["build_prompt"](prompt, klein["ANY_DRESS"], "")


def test_cpu_message_names_both_settings(monkeypatch, tmp_path):
    from types import ModuleType
    if torch.cuda.is_available():
        pytest.skip("this machine has a GPU")
    google, colab = ModuleType("google"), ModuleType("google.colab")
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setenv("NEPALI_PROJECT_DIR", str(tmp_path))
    monkeypatch.delenv("NEPALI_APP_ENGINE", raising=False)
    with pytest.raises(RuntimeError, match='ALLOW_CPU = True and APP_ENGINE = "sd15"'):
        run_cell({"__name__": "__main__"}, "import os, re, gc, csv")


def test_missing_v1_message_names_the_download():
    source = select_cells(CELLS, ["# Stage 7b"])[0]["source"]
    message = source[source.index("No complete v1 LoRA"):][:250]
    assert 'APP_ENGINE = "sd15"' in message and "Quick start" in message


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
