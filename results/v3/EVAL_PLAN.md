# Frozen evaluation plan (v3)

Written on 22 December 2026, before any image of the test prompts exists. The git history shows the date of each change.

## Question

Which setup draws Haku Patasi, Gunyu Cholo and Bakkhu most correctly from prompts in English, Nepali and a mix, and is it better than the present app?

## Setups

| Key | Setup |
|---|---|
| `app_fast` | The present app (commit 02732d5): SD 1.5 + v2 LoRA + Hyper-SD, 8 steps, with the app's own prompt steps (translation, dress words, negative prompt), 512x768 |
| `sd15_v3` | The same app path with the v3 LoRA (only if v3 is trained) |
| `klein_detail` | FLUX.2 klein 4B, 4 steps, no training, prompt plus the fixed garment description (look `final` in `training/details.json`), 640x960. Nepali and mixed prompts are translated first (the glossary of the app, then NLLB-200 1.3B; `training/to_english.py`) |
| `klein_lora` | The same as `klein_detail`, plus the chosen v3 LoRA |

A setup that needs reference photos can be added as a report-only row. It does not take part in the decision.

## Changes before the first test image

- 11:22 UTC: a rating batch has one dress and one reference sheet.
- 12:00 UTC: the present app is commit 02732d5.
- 12:35 UTC: the description text and the translation step of the klein setups are named, after two tests on the development prompts (`dev/`).
- 12:35 UTC: an independent age check flagged 6 of the 24 reference photos, because a person can be under 18. The frozen test uses new reference photos from set 4. The candidates of the test are trained again on set 4 without flagged photos.
- 12:45 UTC: set 4 has only 10 test photos (Haku Patasi 4, Gunyu Cholo 1, Bakkhu 5). Each reference sheet has 8 photos: the test photos first, then training photos. This can help `klein_lora` and `sd15_v3`, because they saw some of these photos. So, if one of them wins by the rule, the Bakkhu and Haku Patasi images are rated again with sheets of test photos only, and the win must stay (lower end of the interval above 0). For Gunyu Cholo this check is not possible.

## Prompts and seeds

- `training/eval_prompts.json`, part `test`: 72 prompts, 24 for each dress (8 English, 8 Nepali, 8 mixed). One seed for each prompt, the same number for each setup.
- All choices (checkpoint, LoRA strength, description text) use the part `dev` (24 other prompts) only.
- Every image counts. No image is made again because it looks bad.

## Rating

- All images are resized to 512x768 JPEG, get random ids. They go to the raters in batches of 8. A batch has one dress and one reference sheet, and the setups are mixed in random order. The key stays away from the raters.
- Two rater families rate every image one time: a GPT model (Astra) and a Claude model. They see the prompt in English, the garment checklist and real reference photos of the dress. They do not know that there are different setups.
- Scores: `authentic` 1 to 5 (main score), `parts` (share of the key garment parts that are right), `ornaments` 1 to 5, `colour_pattern` 1 to 5, `wrong_culture` yes or no, `quality` 1 to 5, `follows_prompt` 1 to 5.

## Analysis

- Main number: the mean of the two families' `authentic` score for each image. Compare setups as paired differences on the same prompt.
- 95% intervals: bootstrap over prompts (10,000 draws), in all and for each dress. The prompt is the unit.
- Power: with a standard deviation of about 1.2 for a paired difference, 72 prompts give a standard error of 0.14. A gain of 0.5 is found with about 94% power. For one dress (24 prompts) the test finds only gains of about 0.7 or more.

## Decision rule

1. A setup can replace `app_fast` only if the lower end of the interval of its overall difference is above 0, and
2. for Haku Patasi the lower end of the interval of its difference is above -0.5 and the difference itself is not below -0.25.
3. If `klein_lora` and `klein_detail` both pass, `klein_lora` wins only if the lower end of the interval of `klein_lora` minus `klein_detail` is above 0. Otherwise the simpler setup (`klein_detail`) wins.
4. If no setup passes, the present app stays.

## Limits known now

The raters are AI models, not people who know Nepali dress. A page for a human rating is made from the same images.
