"""The fixed garment descriptions that the app adds to a prompt that names a dress (English, Nepali or romanized)."""
import json
import re
from pathlib import Path

NAMES = {
    "haku_patasi": r"haku\s*pat[a]*si|haku\s*parsi|हाकु\s*प(टा|ता)सी|हाकु\s*प(टा|ता)सि|हाकु\s*पर्सी",
    "gunyu_cholo": r"gun[yi]+[aou]*\s*-?\s*chol[oi]|chaubandi|gun[y][ou]\b|गुन्य[ुूो]|चौबन्दी|चौवन्दी",
    "bakkhu": r"ba[k]+h?[ua]\b|\bchuba\b|\bangi\b|बख्खु|बक्खु|बख्खू|छुबा",
}
# details.json: several looks for each dress. "final" is the default: the best look of each dress in
# the blind tests on the development prompts (results/v3/dev).
DETAILS = json.loads(Path(__file__).with_name("details.json").read_text(encoding="utf-8"))


def detect(prompt):
    return next((d for d, pat in NAMES.items() if re.search(pat, prompt, re.I)), None)


def enrich(prompt, look="final"):
    d = detect(prompt)
    return f"{prompt.rstrip()} {DETAILS[d][look]}" if d else prompt
