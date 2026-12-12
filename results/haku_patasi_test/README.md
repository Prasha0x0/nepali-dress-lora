# Haku Patasi test and tuning (12 December 2026)

## Goal

Test the live Gradio app with this prompt, with its options and with prompt fixes. Then tune the
settings until the results are good enough, without retraining:

> Generate a beautiful young Newari woman wearing traditional Haku Patasi, traditional ornaments,
> and Newari hairstyle, standing against a simple white background.

"Good enough" was set before the test: a mean authentic score of 4 or more (1 to 5), and a black sari
with a red border in at least 75% of the seeds.

## Method

- 5 rounds, 196 images. Round 1 used the running app. Rounds 2 to 5 ran on the same Colab
  runtime with the same base model, LoRA file, scheduler, steps and seeds. The app refuses a LoRA
  strength above 1.5.
- Models: base SD 1.5, the original Nepal LoRA, and the rated fine-tuned LoRA
  (weights SHA-256 starts `0a684bdd`).
- 3 independent blind AI raters (a multimodal AI model, three separate runs) rated every image. They did not see
  the prompts or the models, and each rater used a different image order.
- The raters used a checklist from published descriptions of Haku Patasi, and 3 reference photos
  from Wikimedia Commons (CC BY-SA):
  - [Haku patasi.jpg](https://commons.wikimedia.org/wiki/File:Haku_patasi.jpg)
  - [Haku Patasi 01](https://commons.wikimedia.org/wiki/File:Women_wearinhg_tradtional_Newari_dress_-_Haku_Patasi_01.jpg)
  - [Haku Patasi 02](https://commons.wikimedia.org/wiki/File:Women_wearinhg_tradtional_Newari_dress_-_Haku_Patasi_02.jpg)
- Checklist: one woman; black sari or wrap; red border; Newari details (white waist sash, gaa shawl,
  dark dotted blouse, red bead necklace, gold tayo pendant); Newari hair; generic or wrong outfit;
  white background; authentic 1 to 5; image quality 1 to 5.

## Result

The target was **not** reached. Tuning raised the mean authentic score from **1.33** (your prompt in
the app today) to **2.92** (best setting). Round 4 scored 2.83 and round 5 scored 2.92, so the gain has
levelled off. The best single images scored 3.67.

| Setting | n | Authentic | Quality | Black sari + red border | Generic |
|---|---|---|---|---|---|
| Your prompt, app defaults, fine-tuned (round 1) | 2 | 1.33 | 4.0 | 0% | 100% |
| Your prompt + Newar category, fine-tuned (round 1) | 2 | 2.50 | 4.0 | 50% | 100% |
| Base SD 1.5, all prompts (rounds 1 and 2) | 28 | 1.35 (1.0 to 1.67 per setting) | 2.0 to 4.0 | 0% | 100% |
| **Best: T6 prompt, strength 2.0, guidance 9, 512x768 (round 5)** | 8 | **2.92** | 2.88 | **75%** | **0%** |
| Same, strength 1.75 (round 5) | 8 | 2.88 | 2.88 | 75% | 12% |
| New Newar category phrase + your prompt (round 5, T7) | 8 | 2.50 | 2.75 | 50% | 12% |

The full table of all settings is in `all_settings.txt`.

### Best prompt (T6)

```
full-body studio photo on a plain white background of a person in traditional newar dress of nepal,
with haku patasi, nyapu shikha, a young woman wearing a knee-length black sari with a broad red border
at the hem, white waist sash, black blouse, red bead necklaces, braided hair with red flowers
```

Negative prompt: `portrait, headshot, half body, man, male, boy, cap, hat, lehenga, pink, magenta,
purple, gold embroidery, face paint, close-up, cropped head, blurry, low quality, distorted, deformed,
extra limbs, bad hands, watermark, text, cartoon, illustration`

Settings: fine-tuned LoRA, strength 1.75 to 2.0, guidance 9, 30 steps, 512 wide x 768 high.

## Findings

1. **The fine-tuned LoRA is too weak at strength 1.0.** At strength 1.0, its images are almost the same
   as base SD 1.5 for the same seed. The Newar look appears only at strength 1.75 to 2.0. The app
   slider stops at 1.5. Strength 2.5 to 3.0 adds artifacts (quality about 2).
2. **SD 1.5 does not know the name "Haku Patasi".** Your wording ("beautiful", "traditional
   ornaments") gives a generic Indian bridal look: pink or red silk with heavy gold. The LoRA responds
   to the words of its training captions: "a person in traditional newar dress of nepal, with haku
   patasi, nyapu shikha".
3. **Naming the garment helps.** "knee-length black sari with a broad red border at the hem, white
   waist sash, red bead necklaces" gives the black sari with red border in 75% of images.
4. **Portrait size helps.** 512x768 gives full-body images. At 512x512, most images are half-body
   crops, so the red hem border is not in the picture.
5. **Negative prompts with culture words have a side effect.** Words such as "indian bride" or "indian
   saree" moved the faces and clothes toward East Asian folk dress. Neutral words (lehenga, pink,
   magenta, gold embroidery, man) did not.
6. **The Nepali input loses the dress name.** The NLLB translation turns "हाकु पतासी" into
   "Haku Dotasi".
7. **The Newar category phrase has an error.** It says "white tapalan cloth". Tapalan is the men's
   Newar dress. The cloth worn at the waist with Haku Patasi is the white patuka (jani). The phrase
   is 69 tokens with your prompt, so it is not cut at the 77-token limit.
8. **The training data limits the result.** Only 135 of the 507 Newar training images have the
   "haku patasi" label. About half of the Newar images show men in tapalan, and many women wear a
   dance variant with trousers. So the LoRA learned a general Newar costume, not Haku Patasi itself.

Faults that remain at the best setting: a white skirt or white blouse in some seeds, a grey studio
backdrop instead of white (the raters marked 0% as white), some cropped heads, and jewelry that is
not Newari.

## What would reach "good enough"

Prompt and setting changes alone stop at about 3 of 5. These steps should help most:

- **App changes (quick):** a tuned Newar phrase (the T6 wording), strength up to 2.5 with 1.75 to 2.0
  for the Newar category, a portrait size option, the neutral negative prompt, and a glossary that
  keeps "हाकु पतासी" as "haku patasi" before translation. Expected effect: about 1.3 to 2.9 for your
  prompt.
- **Retraining (larger):** train on women in Haku Patasi only (remove the men and the trouser dance
  variant), add real photos of both styles (traditional Jyapu wrap and modern full-length drape),
  use one consistent caption word for the dress, and train longer or with a higher rank, so that
  strength 1.0 is enough.

## Files

- `all_settings.txt`: every setting, best first.
- `r1_rated.csv` to `r5_rated.csv`: every image with its settings, scores and rater notes.
- `r1_summary.txt` to `r5_summary.txt`: per-round tables and rater agreement.
- `sheets/`: labeled contact sheets of all 196 images, with scores.
- `ratings/`: the raw sheets of each rater.
- `scripts/`: the test jobs (`rounds.py`), the generators, the blind-set builder, the merge script and
  the rater brief.
