import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from run_cells import select_cells, split_cells  # noqa: E402

NS = {}
_cell = select_cells(split_cells((ROOT / "nepali_dress_lora.py").read_text(encoding="utf-8")), ["# v2 helpers"])[0]
exec(compile(_cell["source"], "<v2 helpers>", "exec"), NS)
person_from_desc, caption_v2 = NS["person_from_desc"], NS["caption_v2"]
bucket_for, negative_for, protect_dress_names = NS["bucket_for"], NS["negative_for"], NS["protect_dress_names"]
ITEM_NAMES = NS["ITEM_NAMES"]

KAGGLE_LABELS = ["haku tapli", "tapalan", "nyapu shikha", "hansuli", "haku patasi", "mangiya",
                 "tharu broad wrist band", "kanthula", "ali band", "tharu waist chain", "bijaith", "sirbandi",
                 "teekma", "cholo", "sirful", "patuki", "gunyo", "chura", "tharu head cloth", "potey", "dori",
                 "dhungri", "chyapte sun", "naugedi"]
PHRASE = "Nepali woman wearing a chaubandi cholo, a traditional cross-over blouse tied with strings, worn with a sari"


def test_item_names_cover_all_kaggle_labels():
    assert set(KAGGLE_LABELS) <= set(ITEM_NAMES)
    assert ITEM_NAMES["haku patasi"].startswith("haku patasi")
    assert "red border" in ITEM_NAMES["haku patasi"]


def test_person_from_desc():
    assert person_from_desc("a woman in a red dress") == "woman"
    assert person_from_desc("a man in a traditional costume is smiling") == "man"
    assert person_from_desc("a man and a woman posing for a picture") == "couple"
    assert person_from_desc("two women in traditional clothing") == "group"
    assert person_from_desc("a group of people walking down a street") == "group"
    assert person_from_desc("a young girl dressed in traditional clothing") == "girl"
    assert person_from_desc("a statue in a temple") == "person"


def test_caption_v2_dress_name_early():
    c = caption_v2("newar", "woman", ["haku patasi", "nyapu shikha"], "a woman in a black and red outfit", "wrap", "x")
    words = c.split()
    assert "haku patasi" in " ".join(words[:12])
    assert c.startswith("a photo of a Newar woman")
    assert len(words) <= 60


def test_caption_v2_no_tags_uses_phrase():
    c = caption_v2("chaubandi_cholo", "woman", [], "a girl in a red shirt and skirt is dancing", None, PHRASE)
    assert c.startswith("a photo of a " + PHRASE)
    assert "dancing" in c


def test_caption_v2_group():
    c = caption_v2("newar", "group", ["haku patasi", "tapalan"], "two women in traditional clothing", "group", "x")
    assert "group of Newar people" in c
    assert "a Newar woman" not in c


def test_caption_v2_dance():
    c = caption_v2("newar", "woman", ["haku patasi"], "a woman dancing", "dance_trousers", "x")
    assert "dance costume with black trousers" in c
    assert "haku patasi" not in c


def test_caption_v2_dance_skirt():
    c = caption_v2("newar", "woman", ["haku patasi", "nyapu shikha"], "a woman posing", "dance_skirt", "x")
    assert "dance costume with a long flared skirt" in c
    assert "haku patasi" not in c and "nyapu shikha" in c


def test_caption_v2_man_no_patasi_words():
    c = caption_v2("newar", "man", ["haku tapli", "tapalan"], "a man holding a sign", None, "x")
    assert c.startswith("a photo of a Newar man wearing")
    assert "tapalan" in c and "haku patasi" not in c


def test_bucket_for():
    assert bucket_for(512, 768) == (512, 768)
    assert bucket_for(683, 512) == (640, 512)
    assert bucket_for(512, 512) == (512, 512)
    assert bucket_for(512, 1024) == (512, 768)
    assert bucket_for(800, 512) == (768, 512)


def test_negative_for():
    w = negative_for("newar")
    assert "man, male" in w and "lehenga" in w and "blurry" in w
    m = negative_for("daura_suruwal")
    assert "woman, female" in m and "man, male, boy" not in m
    n = negative_for(None)
    assert "man, male" not in n and "woman, female" not in n and "half body" in n


def test_detect_category():
    detect = NS["detect_category"]
    user = ("Generate a beautiful young Newari woman wearing traditional Haku Patasi, traditional "
            "ornaments, and Newari hairstyle, standing against a simple white background.")
    assert detect(user) == "newar"
    assert detect("a woman in haku parsi at a jatra") == "newar"
    assert detect("a man in daura suruwal and a dhaka topi") == "daura_suruwal"
    assert detect("an old man wearing a dhaka topi") == "dhaka_topi"
    assert detect("a woman in a sari with a dhaka cholo blouse") == "sari_cholo"
    assert detect("a girl in gunyu cholo") == "gunyu_cholo"
    assert detect("a woman in a CHAUBANDI cholo") == "chaubandi_cholo"
    assert detect("a Tharu woman with silver jewelry") == "tharu"
    assert detect("a Sherpa woman in a chuba") == "sherpa"
    assert detect("a festival in Kathmandu at night") is None
    assert detect("") is None


def test_protect_dress_names():
    assert "haku patasi" in protect_dress_names("हाकु पतासी लगाएकी महिला")
    assert "haku patasi" in protect_dress_names("हाकु पतासि")
    assert "daura suruwal" in protect_dress_names("दौरा सुरुवाल")
    assert protect_dress_names("a plain English prompt") == "a plain English prompt"
