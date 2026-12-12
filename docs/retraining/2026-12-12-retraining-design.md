# Retraining design: clean captions, portrait framing, text-encoder adapter (v2)

Date: 12 December 2026. Status: implemented. Results: `results/v2/README.md`.

## 1. Intent

The app must draw authentic Nepali dresses from a normal prompt. Today it does not. The Haku Patasi
test (`results/haku_patasi_test/README.md`) measured this:

- The test prompt in the v1 app: authentic 1.33 of 5 (3 blind AI raters).
- The best prompt and settings without retraining: 2.92 of 5. That needed a long trigger prompt, LoRA
  strength 1.75 to 2.0 (the app slider stops at 1.5) and a 512x768 image. The gain stopped there.

So the model itself must learn more. This retraining is "v2" of the fine-tuned LoRA.

## 2. Decisions

| Topic | Decision |
|---|---|
| Training photos | Existing photos only: the Stage 3/4 dataset (Kaggle set kept on, Wikimedia Commons) and the Commons Haku Patasi photos. No new photos. |
| Scope | All dresses at once: rebuild the captions and the framing for the whole dataset, and train once. |
| Lineage | Keep the rule of the original brief: the UNet adapter continues from the learned weights of the rated fine-tuned LoRA (v1). New parts may start fresh. |
| Approach | B: clean captions + portrait framing + a new text-encoder adapter (see section 5). |
| Pass test | The best tuned settings (portrait, guidance 9, tuned negative prompt). The app ships them as defaults. |
| Ship rule | The practical rule (section 9). |

## 3. Goals, non-goals and anti-goals

### Goals

1. **Haku Patasi with a plain prompt.** The test prompt (section 8.1), unchanged, must reach a mean
   authentic score of **4.0 or more**, and a black sari with a red border in **75% or more** of
   8 seeds. This must hold with the Newar category and without a category. The test settings are the
   "best tuned settings" that the app will then ship as defaults: portrait 512x768,
   guidance 9, 30 steps, and the tuned negative prompt (section 6.5). LoRA strength 1.0 is the aim;
   up to 1.25 passes (ship rule, section 9).
2. **No clear loss on the other dresses.** For each dress with training photos (Newar, Tharu, Dhaka
   topi, Chaubandi Cholo, Gunyu Cholo, Daura Suruwal), v2 must not be clearly worse than v1 in a blind
   review of the same prompts, settings and seeds. "Clearly worse" = a mean drop of more than 0.25 and
   a paired Wilcoxon test with p below 0.05 over 6 seeds (3 seeds were inside the noise of the
   earlier review).
3. **Lineage is kept and proven.** The v2 UNet adapter starts from the v1 weights, and the notebook
   checks all 256 tensors before training, as it does now.
4. **Nothing is lost.** The preserved original LoRA and the rated v1 LoRA stay unchanged. v2 goes into
   new folders. The run is restart-safe, like the current notebook.

### Non-goals

- New photos, and the 4 dresses that have no photos (Sari with Dhaka cholo, Gurung, Sherpa, Limbu).
  They are expected to stay about where they are. Daura Suruwal (6 photos) will improve little.
- A new base model (SDXL or other), ControlNet, image-to-image, or inpainting.
- Permanent hosting of the app.

### Anti-goals (a failure even if the scores rise)

- A model that needs long trigger prompts or a strength above 1.5 to work.
- Overwriting `original_lora/` or the rated `finetuned_lora/` (v1).
- Results that cannot be compared with v1, because the prompts, seeds or raters changed.
- Men or mixed outfits leaking into women's dress prompts (or the reverse), because captions mix them.

## 4. Constraints and facts

- **Compute:** one free Google Colab T4 (15 GB), with a limited number of GPU hours per day.
- **Base model:** SD 1.5 at the pinned revision. The text encoder reads at most 77 tokens.
- **Data on Drive:** Stage 1 to 4 outputs: 768 training images, 15 hold-out images,
  `captions.csv`, `item_tags.json` (Kaggle item labels per image), and the rated v1 LoRA in
  `finetuned_lora/` (SHA-256 starts `0a684bdd`).
- **Current data facts:**
  - Newar 507, Tharu 189, Dhaka topi 31, Chaubandi Cholo 18, Gunyu Cholo 17, Daura Suruwal 6.
  - In the Newar set, 135 images have the "haku patasi" label. BLIP calls the person a man in 33 of
    them, so about 100 show women. Some labeled women wear a dance variant (tunic and trousers).
- **Current training faults found:**
  - Stage 4 keeps each photo's shape (short side 512 px). But the training dataset class resizes and
    then **center-crops a 512x512 square**. For tall studio photos, this cuts off the head and the
    feet. The model learned half-body crops, and it rarely saw the red hem of the sari.
  - The captions of the Kaggle photos start with "a photo of a person in traditional Newar dress of
    Nepal, with <items>". "Person" hides who wears what. The "newar" category phrase also says
    "white tapalan cloth", but tapalan is the men's dress.
  - Only the UNet adapter learns, so the text encoder never links the dress names to the garments.
  - At strength 1.0, v1 images are almost the same as base SD 1.5 for the same seed.
- **Restart safety:** keep the pattern of stamps, `.part` files, atomic renames and checkpoints.

## 5. Approaches considered

All three share: per-image captions, portrait framing instead of the center-square crop, the UNet
adapter continued from v1, and existing photos only.

| | Approach | Trade-off |
|---|---|---|
| A | UNet adapter only, cleaner data, longer run | Smallest change. The dress names may stay weak words, so the app may still need strength above 1. |
| **B (chosen)** | **A + a new text-encoder adapter** | Teaches the dress names as words. UNet lineage kept; the new part starts fresh (allowed). About 30% more training time. The app loads both parts from one file. |
| C | B + UNet rank grown from 8 to 16 (zero-padded, so it starts unchanged) | Most capacity, more code and risk. Kept as the fallback if B stalls (section 9). |

B was chosen because it attacks the measured cause (the model does not know the dress words) and
keeps the project's continuation rule.

## 6. Design

### 6.1 Caption labels (new step, "Stage 4b")

1. **Who is in the image.** Use the BLIP description and the item labels to tag each image: one
   woman, one man, one girl, one boy, a couple, or a group.
2. **What they wear.** Map the Kaggle item labels to clear names. The plan must list the full label
   set of the Kaggle data and the name for each. Example: `haku patasi` → "haku patasi, a black sari
   with a red border"; `tapalan` → "tapalan, a long dark tunic"; `haku tapli` → "black haku tapli cap".
3. **Check the Haku Patasi images by eye.** The ~135 "haku patasi" images are the core of goal 1. An
   AI reviewer looks at contact sheets and sorts each one into: traditional wrap, modern
   full-length drape, dance variant with trousers, man, or group. Only the first two keep "haku
   patasi" in the caption. The dance variant gets its own words ("Newar dance costume with black
   trousers"). A person can check the sheet of results.
4. **Caption pattern** (exact wording is the builder's call, within 77 tokens):
   `a photo of a <Newar woman | Newar man | ...> wearing <clear item names>, <short BLIP description>`
   The dress name must come early in the caption. Remove "person" and the culture words that BLIP
   adds (as now).
5. Keep caption dropout at 0.05. Write `captions_v2.csv` and `metadata_v2.jsonl`. Keep the v1 files.
6. **Commons Haku Patasi photos.** Commons has only one Haku Patasi series ("Women wearinhg
   tradtional Newari dress - Haku Patasi 01" to "05", CC BY-SA 4.0). Photos 01 and 02 are rater
   references, and 03 to 05 show the same women at the same place. So none of the series goes into
   training: it would let v2 copy the references and inflate the scores. The third reference,
   `Haku_patasi.jpg`, may already be in the Stage 3 download. If it is, remove it from the v2 training
   set and record that in the report.

### 6.2 Framing

- Replace the center-square crop with **aspect-ratio groups**: at least 512x512, 512x768 (portrait)
  and 768x512 (landscape). Each image goes to the group nearest its shape, and is resized to cover
  it and cropped only a little (center crop within the group).
- Batch size stays 1 with gradient accumulation 4, so mixed sizes in one accumulation are fine.

### 6.3 Model and training

| Setting | v1 | v2 |
|---|---|---|
| UNet adapter | rank 8, alpha 8, to_q/k/v/out.0, started from the original LoRA | same shape, **started from v1** (`finetuned_lora/`) |
| Text-encoder adapter | none | **new**: rank 8, alpha 8, q/k/v/out projections of the CLIP text model; starts as a no-op |
| Learning rate | 1e-4 | UNet 1e-4; text encoder 5e-5 |
| Steps | 1000 x grad accum 4 | about **2000 x 4** (about 10 epochs); builder may tune within the time budget |
| Warm-up, schedule | 50, cosine | 100, cosine |
| Min-SNR, flip, dropout | 5, off, 0.05 | same |
| Balancing | square-root by category | square-root by category, plus extra weight for the women's Haku Patasi images so that they get a fair share of views (builder sets the weight; report the share) |
| Framing | 512x512 center crop | aspect-ratio groups (6.2) |
| Checkpoints | every 250 to `checkpoints/` | every 250 to **`checkpoints_v2/`** |
| Output | `finetuned_lora/` | **`finetuned_lora_v2/`** (UNet + text encoder in one `pytorch_lora_weights.safetensors`, plus `training_config.json` with the v1 SHA-256 it started from) |

- Time estimate on a T4: about 85 to 100 minutes. Checkpoints make a disconnect safe.
- During training, every 250 steps, generate validation images at strength 1.0, 512x768, with fixed
  seeds: the Haku Patasi test prompt and one prompt for two other dresses.

### 6.4 Evaluation (same method as the Haku Patasi test)

- Reuse `results/haku_patasi_test/scripts`: blind sets, 3 independent AI raters, the same brief
  and references, the same merge script.
- **Fixed Newar phrase first.** The current Newar category phrase names the men's
  tapalan. Fix it before any test (patuka, not tapalan), and use the fixed phrase for v1 and v2
  alike. All other category phrases stay as they are, so both models get the same prompts.
- **Test settings:** 512x768, guidance 9, 30 steps, the tuned negative prompt of
  section 6.5 (with the category's gender words; none without a category).
- **Test 1 (goal 1):** the test prompt, v1 vs v2, with no category and with the Newar category,
  8 seeds, at strength 1.0 and 1.25, for the final checkpoint and steps 1000 and 1500. 512x512 is
  also generated and reported, but it does not need to pass.
- **Test 2 (goal 2):** the Stage 6 evaluation prompts for the 6 dresses with photos, v1 vs v2, 6 seeds,
  blind review with a per-dress checklist, at the strength and checkpoint chosen in Test 1. The plan
  adds checklists for the other dresses in the same style as the Haku Patasi brief.
- Keep CLIP metrics as a secondary signal only.

### 6.5 App (Stage 7) after v2 passes

- Load v2 as a fourth model ("Fine-tuned v2"), keep v1, and make v2 the default when the ship rule
  (section 9) is met.
- The Newar category phrase is already fixed before the tests (section 6.4).
- New defaults (the tuned settings): image size portrait 512x768 (a square option
  stays), guidance 9, 30 steps, LoRA strength = the strength that passed Test 1 (1.0 or 1.25).
- Tuned negative prompt as the default, with gender words by category (the tested
  negative names men and would hurt men's dresses):
  - common part: `portrait, headshot, half body, lehenga, pink, magenta, purple, gold embroidery,
    face paint, close-up, cropped head` + the current default negative;
  - women's dresses add `man, male, boy, cap, hat`; men's dresses (Daura Suruwal, Dhaka topi) add
    `woman, female`; no category adds nothing.
- Add a small glossary that keeps Nepali dress names before translation (for example "हाकु पतासी" →
  "haku patasi"). The test showed NLLB turns it into "Haku Dotasi".
- Keep the strength slider maximum at 1.5.

## 7. What changes in the notebook

As built (the v1 cells stay unchanged, so v1 can still be rebuilt):

- Setup 3: the shared helpers (caption words, size groups, negative prompts, dress-name glossary and
  dress detection), tested on a PC by `tests/test_v2_helpers.py`.
- Stage 7a: captions v2 and `metadata_v2.jsonl` (restart-safe, with a stamp).
- Stages 7b to 7d: v2 setup, training loop and save, with the text-encoder adapter, the size groups,
  `checkpoints_v2/`, `finetuned_lora_v2/` and a `FORCE_RETRAIN_V2` flag.
- Stage 8: the app changes in 6.5. The tests run outside the notebook (`results/v2/scripts/`).

## 8. Reference data

### 8.1 The test prompt

> Generate a beautiful young Newari woman wearing traditional Haku Patasi, traditional ornaments,
> and Newari hairstyle, standing against a simple white background.

### 8.2 v1 blind scores per dress (Stage 6 blind review, fine-tuned column)

Newar 2.22, Gunyu Cholo 2.78, Dhaka topi 1.89, Chaubandi Cholo 2.00, Daura Suruwal 2.00, Tharu 2.11.
Goal 2 compares v2 with a new v1 run under the same review, not with these numbers directly.

## 9. Ship rule

- **Goal 1 counts as met** when the best checkpoint (steps 1000, 1500 or final) passes Test 1 at
  strength 1.0 or 1.25. The app default strength is then set to the passing value (1.0 if both pass).
- **v2 becomes the app default** when goal 1 is met. If one or more dresses are clearly worse in
  Test 2, v2 is still the default, v1 stays selectable in the app, and the README lists each drop.
- **If goal 1 is not met:** report the results, and decide on fallback C (UNet rank grown to 16)
  separately, because it is more risk and more GPU time.
- **Outcome:** goal 1 was not fully met (3.96 with the Newar category, 1.88 without). v2 was made the
  default anyway, because it scored higher than v1 in both blind tests. See `results/v2/README.md`.

## 10. Left to the builder

- The exact caption templates and the full item-name map (now in Setup 3 of the notebook).
- The exact aspect-ratio groups and crop rules.
- The extra sampling weight for the women's Haku Patasi images.
- The final step count within the T4 time budget.
- The review method details for the label check, and the per-dress checklists for Test 2.
- Small code structure choices inside the notebook.
