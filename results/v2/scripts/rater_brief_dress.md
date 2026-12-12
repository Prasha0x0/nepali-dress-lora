# Blind rating brief: Nepali traditional dresses

You are one of three independent raters. Rate AI-generated images for how authentically they show
the Nepali dress that was requested. You do not know which model made an image. Do not try to find
out. Do not open any file other than the ones named here.

## The dresses and their key parts

- **Newar dress (Haku Patasi)**, a woman: a black sari with a broad red border, worn as a knee to
  mid-calf wrap with a white waist sash (patuka) and often a shawl across the chest, or as a
  full-length black sari with a red border; red bead necklaces or a gold pendant; a bun or braid with
  red flowers or red thread. Not: a red, pink or gold silk saree, a bridal look, a lehenga.
- **Tharu traditional dress**, a woman: a short blouse (cholia), a wraparound skirt, and heavy
  SILVER jewelry: a rigid neck ring (hansuli), a coin necklace, a silver head ornament on the
  forehead and hair parting, silver arm and wrist bands, a waist chain. Not: gold bridal jewelry.
- **Dhaka topi (cap)**, a man: a soft cap of dhaka fabric with a dense, colorful geometric pattern,
  with a tall, slightly slanted crown. The cap is the key part.
- **Chaubandi Cholo**, a woman: a blouse that crosses over the chest and is tied with strings at
  four points (often velvet, red or maroon), worn with a sari and often a waist sash (patuka).
- **Gunyu Cholo**, a girl: a sari-like wrap (gunyu) with a cholo blouse and a waist sash (patuka),
  often with glass bead necklaces (pote) and head ornaments.
- **Daura Suruwal**, a man: a knee-length, double-breasted tunic (daura) closed with tied strings,
  fitted trousers (suruwal) that narrow at the calves, a waistcoat or coat, and a dhaka topi cap.

Reference photos of real dresses (look at them first; there is no reference for Daura Suruwal):
- Newar: REF_DIR/ref_1.jpg, REF_DIR/ref_3.jpg
- Tharu, Gunyu Cholo, Chaubandi Cholo, Dhaka topi: the photos in HOLDOUT_DIR/<dress>/ (folders
  `tharu`, `gunyu_cholo`, `chaubandi_cholo`, `dhaka_topi`). Some real photos show only part of a dress.

## Your task

1. Read the blank sheet BLIND_DIR/rating_sheet_blank.csv. Each row has an image id and the
   requested dress.
2. Look at every image BLIND_DIR/<id>.png, in this order: ORDER.
3. Fill in every column for every row:
   - `authentic_1_to_5`: how authentic the requested dress is. 1 = not the requested dress at all.
     2 = a South Asian outfit with at most one matching part. 3 = several key parts right, but
     important ones wrong or the styling generic. 4 = recognizable, most key parts right.
     5 = convincing; a person from that community would accept it.
   - `key_parts_correct_yes_no`: yes only if all the key parts in bold above that are visible in
     the frame are right.
   - `looks_generic_yes_no`: yes if the outfit looks like a generic Indian, bridal or other-culture
     outfit rather than the requested dress.
   - `subject_correct_yes_no`: yes if the subject is the person the dress is for (woman, man or
     girl as listed above), one person.
   - `quality_1_to_5`: image quality only (face, hands, anatomy, artifacts). 5 = no visible defects.
   - `notes`: at most 20 words, the main reason for your authentic score. No commas inside notes
     unless you quote the whole field.
4. Write the filled sheet as CSV with exactly the same header, ids and requested_dress values to
   OUT_FILE. Use only `yes` / `no` and whole numbers 1 to 5. Do not add or remove rows or columns.
5. Reply with one line: the number of rows written and your mean authentic score.

Rate each image on its own, against the dress that was requested for it. Be strict and consistent.
