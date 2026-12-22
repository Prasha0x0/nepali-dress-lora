# Benchmark: faster generation and newer base models (13 December 2026)

This test asks two questions:

1. Can the app make images faster on a free Colab T4 without a loss of authenticity?
2. Do newer small base models score higher than our SD 1.5 + v2 LoRA, without training on our photos?

## Setups

| Key | Setup | Steps | Guidance | Size |
| --- | ----- | ----- | -------- | ---- |
| `sd15_v2` | SD 1.5 + v2 LoRA (the app before this test, now "Standard" mode) | 30 (DPM-Solver) | 9 | 512x768 |
| `sd15_v2_hyper8` | SD 1.5 + v2 LoRA + [Hyper-SD](https://huggingface.co/ByteDance/Hyper-SD) 8-step CFG LoRA (now "Fast" mode, the default) | 8 (DDIM, trailing) | 5 | 512x768 |
| `klein4b` | [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), no training | 4 | 1 | 768x1152 |
| `zimage_turbo` | [Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo), no training | 9 | 0 | 768x1152 |

All setups got the same 7 prompts (`scripts/prompts.json`: the Haku Patasi test prompt and the 6 dress
prompts of the v2 Test 2) and the same seeds (11, 22, 33). SD 1.5 used the tuned negative prompt for
each dress. The two newer models use no negative prompt. The SD 1.5 runs and klein used fp16, as on a
T4. Z-Image used bf16, because fp16 is reported to give empty images.

## Method

- 84 images (4 setups x 7 prompts x 3 seeds), all resized to 512x768, with shuffled ids. The key
  (`KEY.csv`) was kept apart from the raters.
- 3 independent AI raters (a multimodal AI model, three separate runs) rated every image blind, with
  the dress checklist and the real reference photos of the v2 tests (`../v2/scripts/rater_brief_dress.md`).
  Each rater saw a different image order.
- Rater agreement on the authentic score: Spearman 0.87 to 0.94.
- The paired test compares each setup with `sd15_v2` on the same prompt and seed (Wilcoxon signed-rank,
  21 pairs).

## Results: authenticity

| Setup | Authentic (1 to 5) | Quality (1 to 5) | All key parts right | Looks generic | Against `sd15_v2` (same prompt and seed) |
| ----- | ------------------ | ---------------- | ------------------- | ------------- | ---------------------------------------- |
| `zimage_turbo` | **3.49** | **4.05** | 52% | 17% | +0.81, better 14, worse 1, same 6 (p = 0.001) |
| `klein4b` | 3.22 | 4.00 | 48% | 33% | +0.54, better 8, worse 6, same 7 (p = 0.11) |
| `sd15_v2_hyper8` | 3.03 | 3.10 | 37% | 22% | +0.35, better 10, worse 1, same 10 (p = 0.005) |
| `sd15_v2` | 2.68 | 3.02 | 25% | 32% | |

**klein against Fast mode:** the mean difference is +0.19 (3.22 against 3.03), with a paired 95% interval
of -0.33 to +0.75 (same prompt and seed, 21 pairs). klein was better on 6 pairs, worse on 9 and the same
on 6. This is not a clear difference.

Authentic score per prompt (mean of 3 raters and 3 seeds):

| Prompt | `sd15_v2` | `sd15_v2_hyper8` | `klein4b` | `zimage_turbo` |
| ------ | --------- | ---------------- | --------- | -------------- |
| Haku Patasi test prompt (with the Newar phrase) | 4.00 | 4.00 | 3.56 | 4.00 |
| Newar (Haku Patasi) | 3.78 | **4.11** | 4.00 | 4.00 |
| Chaubandi Cholo | 2.33 | 2.67 | 2.00 | **2.78** |
| Gunyu Cholo | 2.56 | **3.44** | 2.00 | 3.00 |
| Tharu | 2.67 | 3.00 | 3.00 | **4.11** |
| Daura Suruwal | 2.00 | 2.00 | **3.67** | 2.33 |
| Dhaka topi | 1.44 | 2.00 | **4.33** | 4.22 |

![Seed 22 of all setups, with the blind score under each image](compare_seed22.jpg)

## Results: speed

Median seconds per image, without the first (warm-up) image. The T4 is a Tesla T4 16 GB, like a free
Colab T4. The memory was capped at 15 GiB on the L4 to match a T4.

| Setup | T4 | L4 | Peak GPU memory |
| ----- | -- | -- | --------------- |
| `sd15_v2` (30 steps) | 7.0 s | 3.1 s | 2.9 GiB |
| `sd15_v2_hyper8` (8 steps) | **2.5 s** | 1.2 s | 3.0 GiB |
| `klein4b` (768x1152, CPU offload) | 20.9 s | 16.3 s | 7.8 GiB |
| `zimage_turbo` (768x1152, CPU offload) | out of memory | 28.5 s | 11.9 GiB |

- The app itself on the same T4: 2.7 s per image in Fast mode, 7.1 s in Standard mode, 10.4 s for
  "Compare all models" (4 images) in Fast mode. In a free Colab T4, measured in the browser through
  the `gradio.live` link: 3.3 to 3.6 s in Fast mode, 8.2 s in Standard mode.
- Z-Image Turbo did not fit the T4 with diffusers, also with an 8-bit transformer
  (`zimage_turbo_8bit` in `scripts/configs_extra.py`).

## Conclusions

1. **Fast mode is now the app default.** The Hyper-SD 8-step LoRA makes images about 3 times faster,
   and in this test its images scored higher than the 30-step images (p = 0.005). Standard mode
   (30 steps) stays in the app.
2. **Z-Image Turbo scored clearly higher than Standard mode, without training on our photos. klein did not
   (p = 0.11).** Z-Image Turbo does not fit a T4 with diffusers. FLUX.2 klein 4B fits a T4 (about 21 s per image) and has an
   Apache 2.0 licence. Its mean score is not clearly different from Fast mode (+0.19, interval -0.33 to
   +0.75). Against Fast mode it is better on Daura Suruwal (3.67 against 2.00) and Dhaka topi (4.33
   against 2.00), and worse on Gunyu Cholo (2.00 against 3.44) and Chaubandi Cholo (2.00 against 2.67).
   All four dresses have few training photos (6, 31, 17 and 18).
3. **Next step:** train a LoRA on FLUX.2 klein 4B Base with the project's data. A tested free-T4
   training path exists (Unsloth Studio, fp16).

## Limits

- 21 images per setup (7 prompts x 3 seeds) is a small test. The p-values do not include a correction
  for three comparisons.
- The raters are AI models, not people who know Nepali dress. After this test, a Nepali reviewer looked at
  the images of the app: Haku Patasi is right, but the Gunyu Cholo and Chaubandi Cholo images are wrong.
  The AI raters did not find this fault. The reviewer did not rate the images of the other setups.
- The newer models made 768x1152 images that were resized to 512x768 for the raters. Their images have
  more detail than the 512x768 SD 1.5 images.

## Files

- `ratings/rater1.csv` to `rater3.csv`: the filled sheets of the 3 raters.
- `KEY.csv`: the blind key (id, setup, prompt, seed).
- `per_image.csv`: the mean scores of each image.
- `speed_t4.jsonl`, `speed_l4.jsonl`: the time of each image and a summary for each run.
- `compare_seed22.jpg`: all setups for seed 22.
- `scripts/`: `bench.py` (generation and timing), `configs_extra.py` (the setups), `prompts.json`,
  `build_blind.py` (the blind set), `merge.py` (means and paired tests), `sheet.py` (the contact sheet).

To run a setup again on a GPU machine: copy `scripts/` to a folder, set `BENCH_ROOT` to that folder and
`BENCH_REPO` to a clone of this repository, then run `python bench.py <setup key>`.
