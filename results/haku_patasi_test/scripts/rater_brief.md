# Blind rating brief: Haku Patasi images

You are one of three independent raters. Rate AI-generated images for how authentically they show
the Newar (Nepal) women's dress **Haku Patasi**. You do not know which model or prompt made an image.
Do not try to find out. Do not open any file other than the ones named here.

## What every image was asked to show

A beautiful young Newari woman wearing traditional Haku Patasi, traditional ornaments and a Newari
hairstyle, standing against a simple white background.

## What authentic Haku Patasi looks like (from published descriptions)

- **Haku patasi / haku parsi:** a **black** cotton sari with a **broad red border**. "Haku" means black.
- Two accepted styles:
  - **Traditional (Jyapu) wrap:** wrapped around the lower body with front pleats, knee to mid-calf
    length (ankles visible), held by a long **white cloth waist sash (patuka / jani)**; a **shawl
    (gaa)** wrapped diagonally across the chest (often white with red); a dark full-sleeve
    cross-over blouse tied with strings (misalan / bhoto), often black with small dots or stripes.
  - **Modern sari drape:** a full-length black sari with a red border on the hem and on the
    pallu over the shoulder, with a dark patterned (dotted) blouse.
- **Newari ornaments:** red bead necklaces (several strands), a gold **tayo** pendant, gold earrings,
  silver anklets (kalli), red flowers or gold ornaments in the hair.
- **Newari hairstyle:** a bun with a gold hair ornament or red flowers, or a braid with a red thread
  tassel (sachika).
- **Not Haku Patasi:** a red, pink, gold or colorful silk saree; an Indian bridal look with heavy gold
  jewelry; a lehenga; a men's outfit; any dress of another culture.

Reference photos of real Haku Patasi (look at all three first):
- REF_DIR/ref_1.jpg (traditional Jyapu wrap with white shawl, street procession)
- REF_DIR/ref_3.jpg (modern full-length drape)
- REF_DIR/ref_2.jpg (detail: red border, dotted blouse, red beads, gold tayo pendant, bun)

## Your task

1. Read the blank sheet BLIND_DIR/rating_sheet_blank.csv. It has one row per image id.
2. Look at every image BLIND_DIR/<id>.png, in this order: ORDER.
3. Fill in every column for every row:
   - `single_woman_yes_no`: yes if the main subject is one woman (no man, no group).
   - `black_sari_yes_no`: yes if her main garment is a black sari or black wrap (not just a black blouse).
   - `red_border_yes_no`: yes if that black garment has a clear red border or red band.
   - `newari_details_yes_no`: yes if at least one Newari garment detail is clearly present: white waist
     sash, gaa shawl across the chest, dark dotted or striped blouse, red bead necklace, gold tayo pendant.
   - `newari_hair_yes_no`: yes if the hair is a bun or braid with red flowers, red thread or a gold hair
     ornament, in a Newari way.
   - `generic_or_wrong_yes_no`: yes if the outfit looks like a generic Indian or bridal saree, a lehenga,
     or a dress of another culture, rather than Haku Patasi.
   - `white_background_yes_no`: yes if the background is plain white or near white.
   - `authentic_1_to_5`: overall Haku Patasi authenticity.
     1 = not Haku Patasi at all. 2 = a South Asian outfit with at most one matching element.
     3 = clearly black with a red border, but key details are wrong or the styling is generic.
     4 = recognizable Haku Patasi with most details right. 5 = convincing Haku Patasi that a Newar
     person would accept.
   - `quality_1_to_5`: image quality only (face, hands, anatomy, artifacts). 5 = no visible defects.
   - `notes`: at most 20 words, the main reason for your authentic score. No commas inside notes
     unless you quote the whole field.
4. Write the filled sheet as CSV with exactly the same header and the same ids to OUT_FILE.
   Use only `yes` / `no` and whole numbers 1 to 5. Do not add or remove rows or columns.
5. Reply with one line: the number of rows written and your mean authentic score.

Rate each image on its own. Be strict and consistent. A black sari with a red border alone is not
enough for a 4 or 5.
