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

## Changes before the first look at a test image

- 11:22 UTC: a rating batch has one dress and one reference sheet.
- 12:00 UTC: the present app is commit 02732d5.
- 12:35 UTC: the description text and the translation step of the klein setups are named, after two tests on the development prompts (`dev/`).
- 12:35 UTC: an independent age check flagged 6 of the 24 reference photos, because a person can be under 18. The reference photos and the training photos were checked again and changed (see the next line).
- 12:55 UTC: the photo set changed again (set 6; the age rule is now: a photo stays out if a person in it is clearly a child or a young teenager). The reference sheets have held-out photos only (set 6: Haku Patasi 7, Gunyu Cholo 8, Bakkhu 8), so no setup of this test has trained on them. The trained candidates give the faces in the photos zero weight in the loss.
- 13:00 UTC: the description text `final` is now the third version for Haku Patasi and Gunyu Cholo and the first version for Bakkhu, after development test 3.
- 2026-12-22, about 14:05 UTC: the training list lost three more photos (two show a child, one probably a young teenager), and the trained candidates started again from step 0. The held-out reference photos were screened too and stay.
- 2026-12-22, decided 14:32 UTC, written here at about 14:35 UTC: rule 5 (`sd15_v3` against the klein winner). The plan had no rule for this case. At this time the test images of `app_fast` and 13 of `klein_detail` had been made (from 13:20 UTC), but nobody had looked at them or rated them.
- 2026-12-22, about 15:20 UTC: `klein_lora` can have a different LoRA strength for each dress (also 0), chosen on the development prompts only. Reason: development test 4 of an earlier LoRA gave a hint of a difference between the dresses (Bakkhu +0.31 [0.06, 0.62], Gunyu Cholo -0.31 [-0.62, 0.00], 8 prompts each). This is not a proven gain. Where the strength is 0, `klein_lora` and `klein_detail` make the same image. That image is rated one time and counts for both. No test image had been seen or rated at this time.
- 2026-12-22, about 15:22 UTC: klein v7 trains for 1000 steps, and the learning rate goes down over these 1000 steps. Before, the plan was 2000 steps. Reason: development test 4 showed no gain over all dresses. Candidates are steps 500, 750 and 1000.
- 2026-12-22, about 15:31 UTC, before any klein v7 image existed: how to choose the step and the strength. (1) Rate steps 500, 750 and 1000 with strength 1.0 on the 24 development prompts. Take the step with the highest mean authentic score over all dresses, if it passes the garment check and the face check. (2) For this step, the possible strengths are 0, 0.6 and 1.0. For each dress, a strength above 0 is possible only if the lower end of the interval of its difference to `klein_ref` is above 0. If two are possible, take the one with the higher mean. If none is possible, the strength is 0. (3) If the strength is 0 for all dresses, there is no `klein_lora` in the test and no klein LoRA is released.
- 2026-12-22, about 15:31 UTC: the text for Haku Patasi says "one broad red border at the lower edge" and does not name the red edge that crosses the front. A separate test of new wordings runs on development prompts. If a wording wins, the 24 Haku Patasi test images of `klein_detail` are made again with it before any test image is opened or rated, and the development images are compared with the same text on both sides.
- 2026-12-22, about 15:33 UTC, before any klein v7 image existed and before any test image was opened: the test of new wordings for the red edge is cancelled. Real photos show Haku Patasi with a diagonal red edge and also with red only at the hem, so the diagonal edge is a variant and not a requirement. The present text stays for all setups, and no test image is made again. In the garment check, the point for Haku Patasi is now: a red border at the hem of the black wrap, and a correct drape. A diagonal red edge is counted for information only. The points for Bakkhu (no pointed shirt collar, the apron is a separate piece) stay.
- 2026-12-22, 15:42 UTC, before any test image was opened or rated: **the frozen test has two rounds.** Reason: all GPU machines were lost while klein v7 trained, and the development test of the older LoRA showed no gain. Round 1 has `app_fast`, `klein_detail` and `sd15_v3`. Rules 1, 2, 4 and 5 decide, and `klein_detail` takes the place of the klein winner. Round 2 comes later, and only if klein v7 exists and passes the strength rule: `klein_lora` against `klein_detail` on the same prompts, with new ratings for both in the same blind batches, and rule 3 unchanged. The report must say that round 2 was made after round 1 was known.
- Same time: the picture sheet of round 1 follows a fixed rule. For each setup and dress, sort the images by the mean authentic score of the two families, then by the mean quality score, then by the prompt id. Show the best, the middle (position 12 of 24) and the worst.
- 2026-12-22, about 16:14 UTC, after round 1 was known and before any image of these runs existed: the candidates for round 2. A larger GPU (L40S) trains two runs from step 0 with the same photos, shares and seed: `klein_v7m` (the planned klein v7, 1 picture per step) and `klein_v7b4` (4 pictures per step), 1000 steps each. The run `klein_v7` on a T4 is only a reserve for `klein_v7m`. Candidates are the steps 500, 750 and 1000 of both runs. First, all six are rated with strength 1.0 on the 24 development prompts, together with `klein_ref`. The one with the highest mean authentic score over all dresses that passes the garment check and the face check goes on. Then the strengths 0.6 and 1.0 of this one are compared, and the rule for each dress of 15:31 UTC decides (a strength above 0 only if the lower end of its interval is above 0). With this many candidates a lucky winner is likely, so the gain on the development prompts is not reported as a result. Only round 2 decides, with rule 3.
- Same time: all images that are compared in one test come from the same kind of machine. The development images of these candidates and a new `klein_ref` come from the L40S. The test images of round 2 come from a T4, like round 1.
- 2026-12-22, about 16:35 UTC, after round 1: `sd15_v3` passed rules 1 and 2, but it failed the face check that is a condition for the release of a LoRA (12 of 73 faces normal, 21 clearly deformed). It is not published and does not go into the app. The present app (version 2) stays as the light option next to klein. The same face check, with the count of persons who could look under 16, applies to every klein LoRA before a release.
- 2026-12-22, 16:53 UTC, before any test image of round 2 existed: the T4 machine is lost. Both setups of round 2, `klein_lora` and `klein_detail`, are made on the L40S, with the same prompts, seeds, size and precision as in round 1. So all images that round 2 compares come from the same machine. The `klein_detail` images of round 1 (T4) are not used in round 2.
- 2026-12-22, 17:15 UTC, after development test 6 (six checkpoints, strength 1.0) and before any image with strength 0.6 was rated: `klein_v7m` step 500 has the highest mean over all dresses (4.54; `klein_ref` 4.40; the others 4.38 to 4.50) and goes on. Development test 7 rates `klein_ref`, this LoRA with strength 0.6 and with 1.0 again in the same blind batches. Only these new ratings decide the strength for each dress.
- 2026-12-22, 17:19 UTC, before any test image of `klein_lora` existed: the choice for round 2. `klein_v7m` step 500 (SHA-256 0f31ee5a8297...), strength **Bakkhu 1.0, Gunyu Cholo 0, Haku Patasi 0**. Development test 7: Bakkhu with 1.0 +0.56 [0.19, 0.94], with 0.6 +0.38 [0.19, 0.62]; Gunyu Cholo 0.00 [-0.25, 0.25] and -0.12 [-0.31, 0.12]; Haku Patasi 0.00 with both. The garment check is better for Bakkhu (shirt collar 2 of 7 against 6 of 7, separate apron 6 of 8 against 5 of 8). The face check passes: 27 of 28 faces normal, 0 deformed, no copy of a training face, one borderline age flag (15 to 19; two without the LoRA). So in round 2 only the 24 Bakkhu images differ. The other 48 images are the same for both setups and are rated one time.
- 2026-12-22, 17:27 UTC: **round 2 is finished.** `klein_lora` minus `klein_detail`: +0.04 [-0.01, 0.10], Bakkhu +0.12 [-0.04, 0.31]. The lower end is not above 0, so by rule 3 the simpler setup `klein_detail` stays the default and no klein LoRA is released. The gain for Bakkhu on the development prompts (+0.56) did not hold on the test prompts.

The times above are approximate. The git history has the exact times.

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
5. If `sd15_v3` and the klein setup that wins under rule 3 both pass, the klein setup becomes the default only if the lower end of the interval of its overall difference to `sd15_v3` is above 0. Otherwise `sd15_v3` becomes the default, because it is faster and lighter. The other setup that passed stays in the app as an option.

## Limits known now

The raters are AI models, not people who know Nepali dress. A page for a human rating is made from the same images.
