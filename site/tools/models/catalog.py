"""Romanized names, explode directions and close-up views of the parts. Blender axes: X = the wearer's left, -Y = front, Z = up.
ne: only spellings that the garment reference confirms, else None. The names and sentences are in part_text.json."""
import json
import os

MODELS = {
    "haku-patasi": dict(name_en="Haku Patasi", name_ne="हाकु पटासी", name_roman="Haku Patasi", community="Newar women"),
    "gunyu-cholo": dict(name_en="Gunyu Cholo", name_ne="गुन्यु चोलो", name_roman="Gunyu Cholo", community="Women of the hills"),
    "bakkhu": dict(name_en="Bakkhu", name_ne="बख्खु", name_roman="Bakkhu", community="Sherpa, Tamang and Hyolmo women"),
}

G, O = "garment", "ornament"


def p(ne, ro, kind, ex, **k):
    return dict(ne=ne, ro=ro, kind=kind, ex=ex, **k)


FIG = p(None, "", "figure", (0, 0, 0), at=(0, -0.1, 1.45))
HAIR = p(None, "", "figure", (0, 0.10, 0.22), at=(-0.05, -0.05, 1.62), dist=0.9)
TIKA = p(None, "tika", O, (0, -0.16, 0.06), dist=0.7)

PARTS = {
    "haku-patasi": {
        "mannequin": FIG,
        "hair": HAIR,
        "blouse": p(None, "", G, (0, 0, 0.10), at=(-0.19, -0.05, 1.2)),
        "patasi": p("हाकु पटासी", "haku patasi", G, (0, -0.02, -0.30), at=(-0.02, -0.2, 0.52)),
        "jani": p("पटुका", "patuka", G, (0, -0.10, 0.02), at=(-0.05, -0.2, 0.99)),
        "ga": p(None, "ga", G, (0.16, -0.16, 0.16), at=(0.03, -0.2, 1.22)),
        "coral_string": p(None, "", O, (0, -0.34, 0.12), at=(-0.06, -0.2, 1.28), dist=0.9),
        "tayo": p(None, "", O, (0, -0.42, 0.02), dist=0.7),
        "sikha": p(None, "", O, (0, -0.26, 0.20), dist=0.8),
        "earrings": p(None, "", O, (0.0, -0.20, 0.0), dist=0.8, at=(0.08, -0.06, 1.47)),
        "lunswan": p(None, "", O, (-0.22, 0.02, 0.14), view=(-1, 0.1, 0), dist=0.8),
        "hair_flowers": p(None, "", O, (-0.20, 0.16, 0.08), view=(-0.8, 0.5, 0), dist=0.8),
        "tika": TIKA,
        "bangles": p(None, "chura", O, (0, -0.22, -0.06), at=(-0.2, -0.2, 0.95), dist=0.9),
        "kalli": p(None, "", O, (0, -0.24, 0.02), at=(0.1, -0.1, 0.1), dist=0.9),
        "slippers": p(None, "", G, (0, -0.05, -0.16), at=(0.12, -0.12, 0.05), dist=1.0),
    },
    "gunyu-cholo": {
        "mannequin": FIG,
        "hair": HAIR,
        "cholo": p("चौबन्दी चोलो", "chaubandi cholo", G, (0, 0, 0.14), at=(-0.05, -0.2, 1.24)),
        "gunyu": p("फरिया", "phariya", G, (0, -0.02, -0.26), at=(-0.06, -0.25, 0.55)),
        "patuka": p("पटुका", "patuka", G, (0, -0.14, -0.02), at=(0, -0.2, 1.0)),
        "patuka_end": p("पटुका", "patuka", G, (0.10, -0.24, -0.08), dist=1.0),
        "pote_yellow": p("पोते", "pote", O, (0, -0.30, 0.10), at=(0.05, -0.2, 1.2), dist=0.8),
        "pote_green": p("पोते", "pote", O, (0, -0.40, 0.04), at=(-0.05, -0.2, 1.15), dist=0.8),
        "tilhari": p("तिलहरी", "tilhari", O, (0, -0.50, -0.04), dist=0.6),
        "naugedi": p("नौगेडी", "naugedi", O, (0, -0.24, 0.16), at=(0, -0.2, 1.3), dist=0.7),
        "kantha": p("कण्ठा", "kantha", O, (0, -0.18, 0.20), at=(0, -0.2, 1.38), dist=0.7),
        "sirbandi": p("शिरबन्दी", "sirbandi", O, (0, -0.16, 0.20), at=(0, -0.2, 1.6), dist=0.7),
        "madwari": p("माडवारी", "madwari", O, (0, -0.22, 0.04), at=(0.09, -0.1, 1.44), dist=0.7),
        "phuli": p("फुली", "phuli", O, (0.03, -0.16, 0.02), dist=0.55),
        "tika": TIKA,
        "hair_flowers": p(None, "", O, (0.22, 0.04, 0.12), view=(0.8, -0.4, 0), dist=0.8),
        "chura": p(None, "chura", O, (0, -0.24, -0.04), at=(-0.2, -0.2, 0.95), dist=0.8),
        "slippers": p(None, "", G, (0, -0.05, -0.16), at=(0.12, -0.12, 0.05), dist=1.0),
    },
    "bakkhu": {
        "mannequin": FIG,
        "hair": HAIR,
        "blouse": p(None, "honju", G, (0, 0.0, 0.20), at=(-0.2, -0.05, 1.15)),
        "cuffs": p(None, "", G, (0, -0.16, -0.02), at=(-0.25, -0.15, 0.95), dist=0.9),
        "robe_top": p("आङ्गी", "angi", G, (0, -0.04, 0.08), at=(0.08, -0.2, 1.2)),
        "robe": p("बख्खु", "bakkhu", G, (0, 0.02, -0.10), at=(0.15, -0.2, 0.3)),
        "collar": p(None, "", G, (0, -0.14, 0.16), at=(-0.03, -0.2, 1.25), dist=0.9),
        "belt": p(None, "", G, (0, -0.10, 0.0), at=(0.16, -0.1, 1.0)),
        "pangden": p("पाङ्देन", "pangden", G, (0, -0.26, -0.06), at=(0, -0.25, 0.6)),
        "pangden_corners": p(None, "", G, (0, -0.34, 0.0), dist=0.9),
        "kyetig": p(None, "kyetig", O, (0, -0.42, 0.02), dist=0.7),
        "belt_chains": p(None, "", O, (0.05, -0.38, -0.06), dist=0.8),
        "coral_string": p(None, "", O, (0, -0.34, 0.08), at=(-0.06, -0.2, 1.2), dist=0.8),
        "pearl_string": p(None, "", O, (0, -0.28, 0.14), at=(0.05, -0.2, 1.28), dist=0.8),
        "ghau": p(None, "ghau", O, (0, -0.46, 0.0), dist=0.6),
        "earrings": p(None, "", O, (0, -0.20, 0.04), at=(0.08, -0.06, 1.46), dist=0.7),
        "bangles": p(None, "chura", O, (0, -0.24, -0.06), at=(-0.2, -0.2, 0.95), dist=0.8),
        "boots": p(None, "", G, (0, -0.05, -0.16), at=(0.12, -0.12, 0.05), dist=1.0),
    },
}

TEXT = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "part_text.json"), encoding="utf8"))
for _k, _parts in PARTS.items():
    for _n in _parts:
        _parts[_n] = dict(_parts[_n], en=TEXT[_k][_n]["en"], text=TEXT[_k][_n]["sentence"])

# share of triangles in the phone version
LITE = {"patasi": 0.28, "jani": 0.20, "ga": 0.32, "gunyu": 0.30, "robe": 0.24, "patuka": 0.22, "blouse": 0.30, "cholo": 0.30,
        "coral_string": 0.30, "pote_yellow": 0.30, "pote_green": 0.30, "pangden": 0.25, "tika": 1.0, "phuli": 1.0, "belt_chains": 0.25, "kalli": 0.3, "bangles": 0.3, "chura": 0.25}
