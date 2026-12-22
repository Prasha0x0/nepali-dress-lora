"""The fixed garment descriptions that the app adds to a prompt that names a dress (English, Nepali or romanized)."""
import re

NAMES = {
    "haku_patasi": r"haku\s*pat[a]*si|haku\s*parsi|हाकु\s*प(टा|ता)सी|हाकु\s*प(टा|ता)सि|हाकु\s*पर्सी",
    "gunyu_cholo": r"gun[yi]+[aou]*\s*-?\s*chol[oi]|chaubandi|gun[y][ou]\b|गुन्य[ुूो]|चौबन्दी|चौवन्दी",
    "bakkhu": r"ba[k]+h?[ua]\b|\bchuba\b|\bangi\b|बख्खु|बक्खु|बख्खू|छुबा",
}
DETAILS = {
    "haku_patasi": "The dress is Newar haku patasi: a black hand-woven cotton sari with a broad red border at the hem, "
                   "wrapped to the shin with pleats in front, a blouse with sleeves, a white patuka sash wound around "
                   "the waist, red bead and gold necklaces and gold earrings.",
    "gunyu_cholo": "The dress is Nepali gunyu cholo: a fitted red velvet chaubandi cholo blouse with long sleeves that "
                   "crosses over the chest and ties at the side, a long wrapped bright red skirt printed with large "
                   "multicoloured flowers, a wide bright yellow patuka sash wound around the waist, long strands of "
                   "green and yellow pote glass beads with a gold tilhari, a gold sirbandi on the forehead and gold "
                   "earrings.",
    "bakkhu": "The dress is Himalayan bakkhu: a sleeveless floor-length wrap robe of dark silk brocade, crossed in "
              "front and tied at the waist, over a cream silk blouse with long sleeves and a crossed collar, a "
              "pangden apron with narrow horizontal rainbow stripes in front, and a necklace of coral, turquoise "
              "and dzi beads with a gold ghau box.",
}


def detect(prompt):
    return next((d for d, pat in NAMES.items() if re.search(pat, prompt, re.I)), None)


def enrich(prompt):
    d = detect(prompt)
    return f"{prompt.rstrip()} {DETAILS[d]}" if d else prompt
