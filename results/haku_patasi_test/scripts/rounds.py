"""Test jobs for the Haku Patasi prompt on the live Gradio app."""

M_BASE = "Base SD 1.5 (no LoRA)"
M_ORIG = "Original Nepal LoRA"
M_FT = "Fine-tuned Nepali dress LoRA (ours)"
MODELS = {"base": M_BASE, "orig": M_ORIG, "ft": M_FT}
CAT_NONE = "(none)"
CAT_NEWAR = "Newar dress (Haku Patasi)"

DEFAULT_NEG = ("blurry, low quality, distorted, deformed, extra limbs, bad hands, "
               "watermark, text, cartoon, illustration")
STRONG_NEG = ("man, male, beard, cap, trousers, pants, vest, red saree, silk saree, indian bride, "
              "lehenga, heavy gold jewelry, colorful sari, " + DEFAULT_NEG)

PROMPTS = {
    # P0: the test prompt, unchanged
    "P0_user": ("Generate a beautiful young Newari woman wearing traditional Haku Patasi, traditional "
                "ornaments, and Newari hairstyle, standing against a simple white background."),
    # P1: the same words as an image caption (no instruction verb)
    "P1_clean": ("photo of a beautiful young Newari woman wearing traditional haku patasi, traditional "
                 "Newari ornaments and Newari hairstyle, standing against a plain white background"),
    # P2: the caption style that the LoRA was trained on (item labels of the Kaggle set)
    "P2_caption": ("a photo of a person in traditional Newar dress of Nepal, with haku patasi, nyapu shikha, "
                   "a young woman in a black and red traditional dress standing against a white background"),
    # P3: plain visual description (SD 1.5 does not know the name Haku Patasi)
    "P3_visual": ("full-body studio photo of a young Newar woman from Nepal wearing a black cotton sari with a "
                  "broad red border, knee-length, a white cloth sash around the waist, a white shawl across "
                  "the chest, black long-sleeve blouse, red bead necklaces, red flower in braided hair, "
                  "plain white background"),
    # P0 in Nepali: tests the NLLB translation in the app
    "P0_nepali": ("एक सुन्दर युवा नेवारी महिला, परम्परागत हाकु पतासी, परम्परागत गहना र नेवारी केशविन्यासमा, "
                  "साधारण सेतो पृष्ठभूमिमा उभिएकी।"),
}


def job(group, pkey, model, seed, cat=CAT_NONE, strength=1.0, guidance=7.5, steps=30, neg="N0"):
    return {"group": group, "prompt_key": pkey, "prompt": PROMPTS[pkey], "category": cat,
            "model_key": model, "model": MODELS[model], "strength": strength, "guidance": guidance,
            "steps": steps, "seed": seed, "neg_key": neg,
            "negative": STRONG_NEG if neg == "N1" else DEFAULT_NEG}


def round1():
    seeds, jobs = (11, 22), []
    for m in MODELS:                                     # A: user prompt, category off/on
        for cat in (CAT_NONE, CAT_NEWAR):
            for s in seeds:
                jobs.append(job("A_user_prompt", "P0_user", m, s, cat=cat))
    for p in ("P1_clean", "P2_caption", "P3_visual"):    # B: prompt fixes
        for m in MODELS:
            for s in seeds:
                jobs.append(job("B_prompt_fix", p, m, s))
    for p in ("P2_caption", "P3_visual"):                # C: strong negative prompt
        for m in ("base", "ft"):
            for s in seeds:
                jobs.append(job("C_strong_neg", p, m, s, neg="N1"))
    for st in (0.6, 1.3):                                # D: LoRA strength
        for s in seeds:
            jobs.append(job("D_strength", "P2_caption", "ft", s, strength=st))
    for g in (5.0, 10.0):                                # E: guidance
        for s in seeds:
            jobs.append(job("E_guidance", "P2_caption", "ft", s, guidance=g))
    for m in MODELS:                                     # F: Nepali input
        for s in seeds:
            jobs.append(job("F_nepali", "P0_nepali", m, s))
    for i, j in enumerate(jobs, 1):
        j["id"] = f"r1_{i:03d}"
    return jobs


TARGETED_NEG = ("indian bride, lehenga, pink, silk saree, gold embroidery, heavy jewelry, man, male, "
                + DEFAULT_NEG)
PROMPTS.update({
    # T1: as close as possible to the training captions of the Kaggle Newar images
    "T1_caption": ("a photo of a person in traditional newar dress of nepal, with haku patasi, nyapu shikha, "
                   "a woman in a black and red outfit standing against a white background"),
    # T2: training-caption start + the garment details of the test prompt
    "T2_caption_detail": ("a photo of a person in traditional newar dress of nepal, with haku patasi, nyapu "
                          "shikha, a young woman in a black sari with a red border, white waist sash, red bead "
                          "necklaces, hair bun with red flowers, white background"),
    # V1: plain description of the traditional Jyapu wrap
    "V1_traditional": ("full-body photo of a young Nepali Newar woman wearing haku patasi, a knee-length black "
                       "wrap skirt with a broad red hem band, a white cloth sash at the waist, a white shawl "
                       "crossed over the chest, black long-sleeve blouse, red bead necklaces, braided hair with "
                       "red flowers, plain white studio background"),
    # V2: plain description of the modern full-length drape
    "V2_modern": ("full-body photo of a young Nepali Newar woman wearing a plain black cotton sari with a broad "
                  "red border, red border on the pallu over her shoulder, black blouse with small white dots, red "
                  "bead necklace with a gold pendant, hair in a bun, plain white background"),
})


def round2():
    """Run on the Colab runtime directly (the app slider stops at 1.5)."""
    jobs = []
    for p in ("T1_caption", "T2_caption_detail", "V1_traditional", "V2_modern"):
        neg = "N2" if p.startswith("V") else "N0"
        for m, st in (("base", 1.0), ("ft", 1.0), ("ft", 2.0), ("ft", 3.0)):
            for s in (11, 22, 33):
                j = job("R2_" + p.split("_")[0], p, m, s, strength=st, neg="N0")
                j["neg_key"] = neg
                j["negative"] = TARGETED_NEG if neg == "N2" else DEFAULT_NEG
                jobs.append(j)
    for i, j in enumerate(jobs, 1):
        j["id"] = f"r2_{i:03d}"
    return jobs


MILD_NEG = ("man, male, boy, cap, hat, lehenga, pink, magenta, purple, gold embroidery, face paint, "
            "close-up, cropped head, " + DEFAULT_NEG)
TRIGGER = "a photo of a person in traditional newar dress of nepal, with haku patasi, nyapu shikha, "
PROMPTS.update({
    # T3: training-caption trigger + full body + the garment details of the test prompt
    "T3_full_detail": ("a full-body photo of a person in traditional newar dress of nepal, with haku patasi, "
                       "nyapu shikha, a young woman in a black sari with a red border, white waist sash, red "
                       "bead necklaces, braided hair with red flowers, standing against a white background"),
    # T4: what the app would send if the Newar category phrase were the training trigger (raw user prompt)
    "T4_app_sim": TRIGGER + PROMPTS["P0_user"],
})


def round3():
    """Strength 1.5-2.5 around the training trigger, mild negative without culture words."""
    jobs = []
    for p in ("T3_full_detail", "T4_app_sim"):
        for neg in ("N0", "N3"):
            for st in (1.5, 2.0, 2.5):
                for s in (11, 22, 33, 44):
                    j = job("R3_" + p.split("_")[0] + "_" + neg, p, "ft", s, strength=st)
                    j["neg_key"] = neg
                    j["negative"] = MILD_NEG if neg == "N3" else DEFAULT_NEG
                    jobs.append(j)
    for i, j in enumerate(jobs, 1):
        j["id"] = f"r3_{i:03d}"
    return jobs


FULLBODY_NEG = "portrait, headshot, half body, " + MILD_NEG
PROMPTS.update({
    # T5: T3 with the lower garment named, so that the red hem border is in the picture
    "T5_full_hem": ("a full-body photo of a person in traditional newar dress of nepal, with haku patasi, nyapu "
                    "shikha, a young woman wearing a knee-length black sari with a broad red border at the hem, "
                    "white waist sash, black blouse, red bead necklaces, braided hair with red flowers, standing, "
                    "white background"),
})


def round4():
    """Full-body framing: 512x512 vs 512x768, strength 1.5-2.0, guidance 6 vs 9."""
    jobs = []
    for h in (512, 768):
        for st in (1.5, 1.75, 2.0):
            for g in (6.0, 9.0):
                for s in (11, 22):
                    j = job(f"R4_h{h}", "T5_full_hem", "ft", s, strength=st, guidance=g)
                    j["neg_key"], j["negative"], j["height"] = "N4", FULLBODY_NEG, h
                    jobs.append(j)
    for i, j in enumerate(jobs, 1):
        j["id"] = f"r4_{i:03d}"
    return jobs


NEWAR_PHRASE = ("full-body studio photo on a plain white background of a person in traditional newar dress of "
                "nepal, with haku patasi, nyapu shikha, a woman in a knee-length black sari with a broad red "
                "border, white waist sash, red bead necklaces, ")
PROMPTS.update({
    # T6: T5 with the white studio background moved to the front
    "T6_studio": ("full-body studio photo on a plain white background of a person in traditional newar dress "
                  "of nepal, with haku patasi, nyapu shikha, a young woman wearing a knee-length black sari with "
                  "a broad red border at the hem, white waist sash, black blouse, red bead necklaces, braided "
                  "hair with red flowers"),
    # T7: a possible new Newar category phrase + the raw test prompt (what the app would send)
    "T7_app_new_cat": NEWAR_PHRASE + PROMPTS["P0_user"],
})


def round5():
    """Consistency check over 8 seeds at the best round-4 setting (512x768, guidance 9)."""
    seeds, jobs = (11, 22, 33, 44, 55, 66, 77, 88), []
    for p, st in (("T6_studio", 1.75), ("T6_studio", 2.0), ("T7_app_new_cat", 1.75)):
        for s in seeds:
            j = job(f"R5_{p.split('_')[0]}_s{st}", p, "ft", s, strength=st, guidance=9.0)
            j["neg_key"], j["negative"], j["height"] = "N4", FULLBODY_NEG, 768
            jobs.append(j)
    for i, j in enumerate(jobs, 1):
        j["id"] = f"r5_{i:03d}"
    return jobs


ROUNDS = {"r1": round1, "r2": round2, "r3": round3, "r4": round4, "r5": round5}
