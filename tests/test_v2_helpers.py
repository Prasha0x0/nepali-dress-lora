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


def test_detect_category_spellings():
    detect = NS["detect_category"]
    for t in ("gunyu cholo", "Gunyo Cholo", "gunio cholo", "guniyo-cholo", "gunyucholo", "गुन्यु चोलो", "गुन्यू चोलो",
              "गुन्युँ चोलो", "गुनिउ चोलो", "गुन्यु-चोलोमा सजिएकी महिला", "गुन्\u200dयु चोलो"):
        assert detect(t) == "gunyu_cholo", t
    for t in ("bakkhu", "a woman in a bakhu", "Bakkhoo", "bakku", "बख्खु", "बक्खु लगाएकी महिला", "बखु"):
        assert detect(t) == "bakkhu", t
    for t in ("choubandi cholo", "चौबन्दी चोलो", "चौबंदी चोलो"):
        assert detect(t) == "chaubandi_cholo", t
    for t in ("हाकु पटासी", "हाकू पतासि", "haaku patashi", "हाकु पर्सी"):
        assert detect(t) == "newar", t
    for t in ("दौरा सुरुवाल", "दौरा-सुर्वाल", "daura surwal"):
        assert detect(t) == "daura_suruwal", t
    assert detect("ढाका टोपी") == "dhaka_topi"
    assert detect("ढाकाको टोपी लगाएको मानिस") == "dhaka_topi"
    for t in ("the city of Baku at night", "a gun on a table", "Dhaka city street", "a photo of a kantha quilt",
              "a topi antelope", "a man in a sherpa-lined jacket", "a churra sheep", "a British officer in a pith topee"):
        assert detect(t) is None, t


def test_names_of_the_garment_reference():
    detect, names = NS["detect_category"], NS["canonical_names"]
    for t in ("गुन्यू चोली", "गुन्यु चोली", "गुन्यो चोलो", "gunyu choli"):
        assert detect(t) == "gunyu_cholo", t
    for t in ("आङ्गी लगाएकी महिला", "tongkok", "बक्खु।"):
        assert detect(t) == "bakkhu", t
    assert detect("हाकुपटासी।") == "newar"
    for deva, name in (("पटुका", "patuka"), ("पटुकी", "patuka"), ("फरिया", "phariya"), ("मजेत्रो", "majetro"), ("घलेक", "ghalek"),
                       ("तिलहरी", "tilhari"), ("पोते", "potey"), ("नौगेडी", "naugedi"), ("जन्तर", "jantar"), ("कण्ठा", "kantha"),
                       ("शिरबन्दी", "sirbandi"), ("सिरबन्दी", "sirbandi"), ("शिरफूल", "sirful"), ("चेप्टे सुन", "chyapte sun"),
                       ("माडवारी", "madwari"), ("ढुङ्ग्री", "dhungri"), ("ढुंग्री", "dhungri"), ("बुलाकी", "bulaki"), ("फुली", "phuli"),
                       ("मुगा", "coral"), ("फिरोजा", "turquoise"), ("पाङ्देन", "pangden"), ("पाङदेन", "pangden"), ("श्यादे", "shyade")):
        assert names(deva) == name, deva
        assert names(deva + "को") == name + " को", deva


def test_ordinary_english_stays_as_it_is():
    for t in ("a hanging chad on a ballot", "Lake Chad at sunset", "keta salmon in a river", "manis and pedis in a salon",
              "Akash and his friends", "the Seto Inland Sea at dawn", "Sanga cattle", "Jantar Mantar in Delhi", "a kantha quilt",
              "a topi antelope", "a portrait of my Ma in Patan", "a parade in Bali", "a churro stand", "fully dressed people",
              "a coral reef and a turquoise sea", "a mandarin duck", "a pattern of tulips", "potted plants", "a Punjabi choir"):
        assert NS["describe_ornaments"](to_en(t)) == t and not fake_translate.calls, t


def fake_translate(text):
    """A bad translator: it loses every Latin word."""
    fake_translate.calls.append(text)
    return "translated text"


def to_en(text):
    fake_translate.calls = []
    return NS["prompt_to_english"](text, fake_translate)


def test_prompt_english_is_not_changed():
    user = ("Generate a beautiful young Newari woman wearing traditional Haku Patasi, traditional "
            "ornaments, and Newari hairstyle, standing against a simple white background.")
    assert to_en(user) == user and not fake_translate.calls
    assert to_en("a man in a red coat near the market") == "a man in a red coat near the market"


def test_prompt_devanagari_keeps_the_dress_name():
    out = to_en("गुन्यु चोलो लगाएकी महिला, मन्दिर अगाडि")
    assert len(fake_translate.calls) == 1 and "gunyu cholo" in fake_translate.calls[0]
    assert out == "translated text, gunyu cholo"


def test_prompt_mixed_translates_only_the_nepali_words():
    out = to_en("a woman wearing बख्खु and पटुका near an old मन्दिर in the mountains")
    assert fake_translate.calls == ["मन्दिर"]
    assert out == "a woman wearing bakkhu and patuka near an old translated text in the mountains"


def test_prompt_romanized():
    out = to_en("euta keti gunyo cholo lagayeki, mandir ko agadi")
    assert out == "a young woman wearing gunyu cholo, in front of temple"
    assert to_en("rato bakhu lagaeki mahila himal ma") == "woman wearing red bakkhu, in snowy mountain"
    assert to_en("Bhaktapur ma haku patasi") == "in Bhaktapur haku patasi" and "in Bhaktapur" in to_en("Bhaktapurma euta keti")
    assert "water" in to_en("pani bokeki mahila") and "water" not in to_en("euti keti pani")
    assert to_en("seto mandir") == "white temple"
    out = to_en("haku patasi lagayeki sundar mahila, hasdai, seto patuka")
    assert out == "beautiful woman wearing haku patasi, smiling, white patuka"
    assert not fake_translate.calls


def test_romanized_words_from_the_klein_prompts():
    assert to_en("bakkhu lagayeki adhabainse mahila") == "middle-aged woman wearing bakkhu"
    assert to_en("bakkhu lagayeki adhbainse mahila") == "middle-aged woman wearing bakkhu"
    assert to_en("gunyu cholo lagayeki hajuraama") == "grandmother wearing gunyu cholo"
    assert to_en("hajurama sirak sukhauna") == "grandmother quilt to dry"
    out = to_en("haku patasi lagayeki mahila jhulungo ma, sunka gahana, rato chhata dekhiyos")
    for words in ("in hammock", "gold jewelry", "red umbrella"):
        assert words in out, out
    assert "dekhiyos" not in out
    assert "hos" not in to_en("rato bakkhu lagayeki mahila hos").split()
    for t in ("a hostel for hosts", "the hos", "a chat about a hammock", "siraks and drama"):
        assert to_en(t) == t


def test_klein_category():
    cat, garment = NS["klein_category"], NS["GARMENT_OF"]
    for t, g in (("हाकु पटासी", "haku_patasi"), ("haku patasi", "haku_patasi"), ("gunyo cholo", "gunyu_cholo"),
                 ("chaubandi cholo", "gunyu_cholo"), ("चौबन्दी चोलो", "gunyu_cholo"), ("bakhu", "bakkhu"), ("बख्खु", "bakkhu"),
                 ("a woman in a chuba", "bakkhu"), ("a Sherpa woman in a chuba", "bakkhu"), ("छुबा", "bakkhu"),
                 ("angi lagayeki mahila", "bakkhu"), ("aangi", "bakkhu"), ("आङ्गी", "bakkhu")):
        assert garment[cat(t)] == g, t
    assert cat("a Sherpa guide") == "sherpa" and "sherpa" not in garment
    for t in ("a street in Kathmandu", "an angry man", "a singing bird", "Angie at the market", "a hanging lamp"):
        assert cat(t) is None, t


def test_klein_prompt():
    f, texts = NS["klein_prompt"], NS["GARMENT_TEXT"]
    assert f("a woman in haku patasi", "newar") == "a woman in haku patasi. " + texts["haku_patasi"]
    assert f("A woman.", "chaubandi_cholo") == "A woman. " + texts["gunyu_cholo"]
    assert f("a man", "daura_suruwal", "Nepali man wearing x") == "a man. A Nepali man wearing x."
    assert f("a red temple", None) == "a red temple"


def test_klein_prompt_keeps_the_colours_of_the_user():
    f, texts = NS["klein_prompt"], NS["GARMENT_TEXT"]
    t = f("a woman in a blue bakkhu", "bakkhu")
    assert "robe of blue silk brocade" in t and "dark" not in t and "cream silk blouse" in t
    t = f("a woman in a green silk gunyu cholo", "gunyu_cholo")
    assert "fitted green velvet" in t and "wrapped green skirt" in t and " red " not in t and "bright yellow patuka" in t
    t = f("a woman in gunyu cholo with a blue blouse and a white sash", "gunyu_cholo")
    assert "fitted blue velvet" in t and "bright red skirt" in t and "wide white patuka sash" in t
    t = f("a dark green chaubandi cholo", "chaubandi_cholo")
    assert "fitted dark green velvet" in t and "bright red skirt" in t
    t = f("a woman in a blue haku patasi with a yellow border", "newar")
    assert "a blue hand-woven cotton sari" in t and "fitted dark blouse" in t
    assert "broad yellow border" in t and "the yellow border crosses" in t and "red border" not in t
    # the colours that the description has already, and colours of other things, change nothing
    for words, cat, g in (("the red border of her black haku patasi", "newar", "haku_patasi"),
                          ("a black and red haku patasi", "newar", "haku_patasi"),
                          ("a red-bordered haku patasi", "newar", "haku_patasi"),
                          ("a red gunyu cholo", "gunyu_cholo", "gunyu_cholo"),
                          ("a woman in gunyu cholo at a white temple, blue sky", "gunyu_cholo", "gunyu_cholo"),
                          ("a woman in bakkhu, green hills", "bakkhu", "bakkhu")):
        assert f(words, cat).endswith(". " + texts[g]), words
    assert "blue" in f(to_en("nilo bakkhu lagayeki mahila"), "bakkhu").split("The dress is")[1]


def test_garment_texts_are_the_final_texts_of_the_blind_test():
    import json
    details = json.loads((ROOT / "training" / "details.json").read_text(encoding="utf-8"))
    assert NS["GARMENT_TEXT"] == {k: v["final"] for k, v in details.items()}


def test_garment_texts_have_a_colour_for_each_main_part():
    """If a text in the table changes, the colour rule must still find the parts."""
    for g, parts in NS["_MAIN_PARTS"].items():
        for part in parts:
            assert NS["recolour"](NS["GARMENT_TEXT"][g], part, "violet").count("violet") == 1
            assert len(NS["recolour"](NS["GARMENT_TEXT"][g], part, "red").split()) <= len(NS["GARMENT_TEXT"][g].split())


def test_describe_ornaments():
    d = NS["describe_ornaments"]
    assert d("a woman with potey and tilhari") == ("a woman with potey, a glass bead necklace and tilhari, a long gold "
                                                   "pendant on a green glass bead necklace")
    assert d("a potey necklace") == "a potey, a glass bead necklace"
    assert d("a red sari") == "a red sari"
    assert d(d("a woman with potey")) == d("a woman with potey")


def test_is_flagged_has_one_rule():
    f = NS["is_flagged"]
    assert f("newar", "tharu", 0.61) and f("newar", "tharu", "0.9")
    assert not f("newar", "tharu", 0.6) and not f("newar", "newar", 0.9)


def test_open_run(tmp_path):
    open_run, finish_run = NS["open_run"], NS["finish_run"]
    a = open_run(tmp_path, "aaaaaaaaaa", {"lr": 1})
    assert open_run(tmp_path, "aaaaaaaaaa", {"lr": 1}) == a                  # a resume
    b = open_run(tmp_path, "bbbbbbbbbb", {"lr": 2})
    assert b != a                                                            # other data or settings: a new run
    finish_run(a)
    c = open_run(tmp_path, "aaaaaaaaaa", {}, force=True)
    assert c not in (a, b)                                                   # forced: never the finished run
    assert open_run(tmp_path, "aaaaaaaaaa", {}, force=True) == c             # an interrupted forced run continues
    finish_run(c)
    assert open_run(tmp_path, "aaaaaaaaaa", {}, force=True) not in (a, b, c)
    d = open_run(tmp_path, "bbbbbbbbbb", {}, force=True)
    assert d != b                                                            # forced: not the older unforced run


def test_run_fingerprint(tmp_path):
    fp = NS["run_fingerprint"]
    f = tmp_path / "a.jpg"
    f.write_bytes(b"1")
    one = fp([f], ["p"], {"lr": 1})
    assert one == fp([str(f)], ["p"], {"lr": 1})
    assert one != fp([f], ["q"], {"lr": 1}) and one != fp([f], ["p"], {"lr": 2})
    f.write_bytes(b"2")
    assert one != fp([f], ["p"], {"lr": 1})


def test_last_checkpoint(tmp_path):
    for n, files in ((250, 2), (1000, 2), (1250, 1)):
        d = tmp_path / f"step_{n}"
        d.mkdir()
        for name in ("state.pt", "pytorch_lora_weights.safetensors")[:files]:
            (d / name).write_bytes(b"x")
    assert NS["last_checkpoint"](tmp_path).name == "step_1000"
    assert NS["last_checkpoint"](tmp_path / "none") is None


def test_resumable_sampler_continues():
    S = NS["ResumableSampler"]
    take = lambda s, n: [i for _, i in zip(range(n), s)]
    for weights in (None, [1, 5, 1, 1, 9]):
        full = take(S(5, 42, weights), 23)
        first = S(5, 42, weights)
        head = take(iter(first), 8)
        assert head + take(S(5, 42, weights, drawn=len(head)), 15) == full
    assert sorted(take(S(5, 1), 5)) == [0, 1, 2, 3, 4]


def test_protect_dress_names():
    assert "haku patasi" in protect_dress_names("हाकु पतासी लगाएकी महिला")
    assert "haku patasi" in protect_dress_names("हाकु पतासि")
    assert "daura suruwal" in protect_dress_names("दौरा सुरुवाल")
    assert protect_dress_names("a plain English prompt") == "a plain English prompt"
