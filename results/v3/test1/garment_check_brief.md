You check single garment details in AI-made images of traditional Nepali women's dress. The ref_*.jpg sheet shows real photos. The b*_a.jpg and b*_b.jpg sheets show the images; the id is above the top left corner of each image. Judge each image alone and only what you can see. Use null when the detail is hidden or outside the picture.

One JSON line per image with "id" and these fields:
- haku_patasi: "red_hem" (1 if a red border runs along the hem of the black wrap), "sari_drape" (1 if it looks like one wrapped cloth with folds, 0 if it looks like a sewn skirt with a band), "hem_ok" (1 if the hem is at the shin or ankle), "diagonal_edge" (1 if a red edge also crosses the front diagonally; this is a correct variant and not necessary, so do not count 0 as a fault).
- gunyu_cholo: "crossover_front" (1 if one front panel clearly crosses over the other and closes at the side), "wound_sash" (1 if the waist sash is wound), "beads_at_neck" (1 if the bead strands hang from the neck).
- bakkhu: "shirt_collar" (1 if the inner blouse has a pointed Western shirt collar), "crossed_collar" (1 if a flat collar band crosses in a V), "apron_separate" (1 if a striped apron is a separate piece with its own top and side edges, 0 if the stripes look like a part of the robe, null if there are no stripes), "ankle_length" (1 if the robe reaches the ankles).
- for every image: "face_ok" (1 if the faces look normal), "note" (at most 8 words).
Output only the JSON lines in one block: === FILE: check_<your worker name>.jsonl === ... === END FILE ===
