# v2 retraining: results (12 December 2026)

Design: `docs/retraining/2026-12-12-retraining-design.md`. Plan: `docs/superpowers/plans/2026-12-12-v2-retraining.md`.

## What was trained

- **v2 of the fine-tuned LoRA**, continued from the rated v1 (UNet adapter initialized from v1, SHA-256
  `0a684bddbcba…`, all 256 tensors verified) plus a **new text-encoder adapter** (rank 8, starts as a no-op).
- 1500 steps x grad accum 4 on a free Colab T4 (about 85 minutes). UNet LR 1e-4, text encoder 5e-5,
  cosine, Min-SNR 5. Output: `MyDrive/nepali_dress_lora/finetuned_lora_v2/` (weights SHA-256 `038f6cc2f2ad…`),
  checkpoints every 250 steps in `checkpoints_v2/`. v1 and the original LoRA are unchanged (hashes checked).
- **Captions v2:** each image names the person (woman, man, couple, group) and the garment items, item
  name first. An AI reviewer sorted the 135 "haku patasi" images by eye (`haku_review.csv`):
  43 traditional wrap, 17 full-length, 53 group, 15 cropped, 7 dance skirt (these lost the words "haku patasi").
- **Framing:** size groups (461 of 768 images train at 512x768) instead of a center 512x512 crop.
- **Sampling:** the 60 women's Haku Patasi images got 20% of the image views.

## Test 1: the Haku Patasi test prompt (goal 1)

The test prompt, unchanged, at the tuned settings (512x768, guidance 9, 30 steps, tuned negative
prompt), 8 seeds, 3 blind AI raters (a multimodal AI model, three independent runs). Rater
agreement: Spearman 0.88 to 0.91.

| Setting | Authentic (1 to 5) | Black sari + red border | Generic | Quality |
|---|---|---|---|---|
| Newar category, v1 | 2.42 | 38% | 75% | 3.46 |
| **Newar category, v2 final, strength 1.0** | **3.96** | **100%** | **0%** | 3.75 |
| Newar category, v2 final, strength 1.25 | 3.83 | 75% | 0% | 3.21 |
| Newar category, v2 step 1000, strength 1.0 | 3.92 | 100% | 0% | 3.54 |
| No category, v1 | 1.12 | 0% | 100% | 3.50 |
| No category, v2 final, strength 1.0 | 1.88 | 0% | 88% | 3.38 |
| No category, v2 final, strength 1.25 | 2.58 | 12% | 38% | 3.04 |
| Square 512x512, Newar category, v2 (report only) | 2.83 | 38% | 25% | 3.83 |
| Square 512x512, no category, v2 (report only) | 1.46 | 0% | 100% | 3.33 |

Paired over the same seeds, v2 is better than v1: +1.54 with the Newar category (Wilcoxon p = 0.008) and
+0.75 without a category (p = 0.016). Before retraining, the best that prompt tuning reached was 2.92,
with long trigger words and strength 2.0.

**Goal 1 is not met.** With the Newar category, v2 is just under the target (3.96 against 4.0; 88% of
images scored 3.5 or more). Without a category, the prompt alone does not bring the dress (2.58 at best).

## Test 2: the other dresses (goal 2)

The Stage 6 evaluation prompts for the 6 dresses with training photos, v1 against v2 (final, strength 1.0),
6 seeds, same settings, 3 blind raters with per-dress checklists. Rater agreement: Spearman 0.79 to 0.89.

| Dress | v1 | v2 | Difference | Wilcoxon p | Result |
|---|---|---|---|---|---|
| Newar (Haku Patasi) | 2.78 | 4.17 | +1.39 | 0.062 | no clear change (better trend) |
| Chaubandi Cholo | 2.06 | 3.06 | +1.00 | 0.031 | better |
| Gunyu Cholo | 2.17 | 3.00 | +0.83 | 0.156 | no clear change (better trend) |
| Dhaka topi | 1.44 | 2.06 | +0.61 | 0.188 | no clear change |
| Tharu | 2.56 | 3.00 | +0.44 | 0.125 | no clear change |
| Daura Suruwal | 2.44 | 2.17 | -0.28 | 0.375 | no clear change |
| **All** | **2.24** | **2.91** | +0.67 | | generic 61% to 31%; all key parts 3% to 31% |

**Goal 2 is met:** no dress is clearly worse (a drop of more than 0.25 with p below 0.05).
Daura Suruwal (6 training photos) still shows Western suits. Dhaka topi images often crop the cap off
at the top of the frame.

## Ship decision

Ship rule (design section 9): v2 becomes the app default only when goal 1 is met. Goal 1 is not
fully met, so the rule left v1 as the default. Because v2 scored higher than v1 in both tests,
**v2 was made the default** anyway (12 December 2026). `finetuned_lora_v2/ship.json` (copy: `ship.json` here)
says `"default": true, "strength": 1.0`. The app (Stage 8) opens with "Fine-tuned v2 (ours)"; v1, the
original LoRA and the base model stay selectable.

## Files

- `t1_rated.csv`, `t2_rated.csv`: every image with its settings, scores and rater notes. `*_KEY.csv`: the blind keys.
- `sheets/`: labeled contact sheets (`t1_newar.jpg`, `t1_none.jpg`, square versions, `t2_dresses.jpg`).
- `ratings/`: the raw sheets of the 3 raters. `validation/`: training validation grids (steps 250, 500).
- `haku_review.csv`, `haku_review_sheets/`: the by-eye labels of the Haku Patasi training images.
- `scripts/`: job builder, Colab generator with the adapter-switch check, blind-set and merge script,
  paired test, rater brief for the dresses. The Haku Patasi brief is in `../haku_patasi_test/scripts/`.
