<h1 align="center">Nepali Traditional Dress Generator</h1>

<p align="center">
  A LoRA for Stable Diffusion 1.5 that makes images of Nepali traditional dresses.<br>
  Trained in two rounds, rated blind by AI raters, with a Gradio app for English and Nepali prompts.
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/Prasha0x0/nepali-dress-lora/blob/main/nepali_dress_lora.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
</p>

<p align="center">
  On the <a href="https://dress.prashansa.com.np">project site</a>, you can turn 3D models of
  Haku Patasi, Gunyu Cholo and Bakkhu to explore each dress part by part. You can also see how a
  diffusion model makes an image from noise and read the project paper. Browse the
  <a href="https://huggingface.co/datasets/HFprasha/nepali-traditional-dress">public photo collection
  on Hugging Face</a>.
</p>

<p align="center">
  <img src="assets/v2_haku_patasi_outdoor.jpg" width="140" alt="v2: a woman in Haku Patasi, outdoors">
  <img src="assets/v2_gunyu_cholo.jpg" width="140" alt="v2 image for the Gunyu Cholo prompt: a printed blouse and a wrap skirt">
  <img src="assets/v2_chaubandi_cholo.jpg" width="140" alt="v2 image for the Chaubandi Cholo prompt: a printed blouse and a wrap skirt">
  <img src="assets/v2_tharu.jpg" width="140" alt="v2: a woman in Tharu dress">
  <img src="assets/v2_haku_patasi_studio.jpg" width="140" alt="v2: a woman in Haku Patasi, studio">
  <br>
  <sub>Made by v2. Prompts, left to right: Haku Patasi, Gunyu Cholo, Chaubandi Cholo, Tharu dress, Haku Patasi.</sub>
</p>

> **What a Nepali reviewer says (December 2026):** the Haku Patasi images are right. The Gunyu Cholo and
> Chaubandi Cholo images are **wrong**: they do not show the dress that people in Nepal know by these
> names. Work on this is in progress. Until then, use this project for Haku Patasi.

General image models often make "Nepali-inspired" clothes: a red bridal sari, or a costume from
another culture. This project trains Stable Diffusion 1.5 on photos of the real dresses. It continues
the training of an existing Nepal LoRA
([`sushan98/nepal-lora-test`](https://huggingface.co/sushan98/nepal-lora-test)). An AI model rates the
images of each version in three independent blind runs.

## v1 and v2 side by side

<table>
  <tr>
    <th></th>
    <th>Haku Patasi</th>
    <th>Chaubandi Cholo</th>
    <th>Gunyu Cholo</th>
    <th>Dhaka topi</th>
  </tr>
  <tr>
    <th>v1</th>
    <td align="center"><img src="assets/cmp_v1_haku_patasi.jpg" width="160" alt="v1, Haku Patasi prompt: black sari and heavy necklaces, no red-bordered sari or shawl"><br><sub>2.3 of 5</sub></td>
    <td align="center"><img src="assets/cmp_v1_chaubandi_cholo.jpg" width="160" alt="v1, Chaubandi Cholo prompt: white shirt, scarf and blue skirt"><br><sub>2.0 of 5</sub></td>
    <td align="center"><img src="assets/cmp_v1_gunyu_cholo.jpg" width="160" alt="v1, Gunyu Cholo prompt: a plain red sari"><br><sub>2.0 of 5</sub></td>
    <td align="center"><img src="assets/cmp_v1_dhaka_topi.jpg" width="160" alt="v1, Dhaka topi prompt: a plain dark cap, close-up"><br><sub>1.7 of 5</sub></td>
  </tr>
  <tr>
    <th>v2</th>
    <td align="center"><img src="assets/cmp_v2_haku_patasi.jpg" width="160" alt="v2, Haku Patasi prompt: black sari with red borders, full body"><br><sub>4.3 of 5</sub></td>
    <td align="center"><img src="assets/cmp_v2_chaubandi_cholo.jpg" width="160" alt="v2, Chaubandi Cholo prompt: patterned cholo with red waist sash"><br><sub>4.0 of 5</sub></td>
    <td align="center"><img src="assets/cmp_v2_gunyu_cholo.jpg" width="160" alt="v2, Gunyu Cholo prompt: red cholo and gunyu wrap"><br><sub>4.0 of 5</sub></td>
    <td align="center"><img src="assets/cmp_v2_dhaka_topi.jpg" width="160" alt="v2, Dhaka topi prompt: a man in a patterned Dhaka topi"><br><sub>4.0 of 5</sub></td>
  </tr>
</table>

<sub>Each column uses the same prompt and seed for v1 and v2. The score is the mean of 3 blind AI
raters. **We picked these 4 pairs because their scores rose a lot.** They are not typical: the mean gain
over all seeds is smaller (see [Results](#results)). The AI raters gave 4.0 to the Chaubandi Cholo and
Gunyu Cholo images of v2, but the Nepali reviewer says that images of both dresses are wrong. Trust the
reviewer.</sub>

## Quick start in Google Colab (about 3 minutes)

1. Open the notebook with the link above. Colab selects a T4 GPU runtime. If it does not, select
   **Runtime > Change runtime type > T4 GPU**.
2. Select **Runtime > Run all**. Colab shows a warning, because the notebook comes from GitHub.
   Click **Run anyway**.
3. Wait for the `gradio.live` link in the app cell (about 2 to 3 minutes). The app also shows
   below the cell. The link stays open while the cell runs.
4. Type a prompt in English, Nepali or romanized Nepali, for example: "A young Newari woman wearing
   traditional Haku Patasi, standing against a white background." Then select **Generate**.

"Run all" stops at the app cell. If you stop the app, the notebook stops too. The training starts only
if you set `RUN_FULL_PIPELINE = True`. The quick start does not use Google Drive, so it does not ask for access. The
Nepali translator loads in the background: English prompts work at once, and Devanagari prompts work
about one minute later.

Everyone who has the `gradio.live` link can use the app while the cell runs. To ask for a login, set
`APP_PASSWORD` in Setup 2 (the user name is `friend`). The app makes one image at a time, and at most
20 requests wait in the queue.

If Colab gives you no GPU, the notebook stops with a message. Try again later.

## What the app does

- **See the image form from noise:** a diffusion model starts from random noise and removes a part of
  it at each step. The app shows each step live. After that, a slider goes from pure noise (step 0) to
  the final image.
- **Prompts in English, नेपाली, romanized Nepali, or a mix:** for example "हाकु पटासी लगाएकी महिला",
  "haku patasi lagayeki mahila" or "a woman in हाकु पटासी". A glossary knows many spellings of the dress
  and ornament names (gunyu, gunyo or gunio cholo; bakkhu, bakhu or bakkhoo). NLLB-200 translates the
  other Devanagari words, because SD 1.5 reads English only. Common romanized words are translated one
  by one, so write simple phrases.

<img src="assets/app_example.jpg" align="right" width="230" alt="An image from the app in Fast mode: a woman in a black sari with a red border, a white shawl and red bead necklaces">

- **Models:** base SD 1.5, the original Nepal LoRA, v1 and v2. v2 is the default.
- **Mode:** **Fast** (the default) adds the [Hyper-SD](https://huggingface.co/ByteDance/Hyper-SD) 8-step
  LoRA: 8 steps, guidance 5. **Standard** is the setting of the v2 tests: 30 steps, guidance 9. In a
  blind test, Fast mode was about 3 times faster and also scored higher (see
  [Fast mode and newer base models](#fast-mode-and-newer-base-models)).
- **Dress (optional):** adds the exact description of the dress to the prompt. With no choice, the
  app looks for a dress name in the prompt (for example "Haku Patasi") and uses that dress. The status
  line shows the dress that it found. If you name two dresses, the app asks you to choose one. **Bakkhu** is in the list for the
  next model. v2 has no training photos of it.
- **Defaults from the tests:** portrait 512x768, LoRA strength 1.0, and a negative prompt for each
  dress.
- **Compare:** makes the same prompt and seed with all models, side by side.
- **Speed on a T4:** one 512x768 image takes about 4 to 5.5 seconds in Fast mode and about 9 to 10
  seconds in Standard mode, from the click to the final image in the browser (December 2026). The live
  steps add less than 0.2 seconds.

The image on the right comes from the app in Fast mode (seed 77, on a T4). The prompt was "Generate a
beautiful young Newari woman wearing traditional Haku Patasi, traditional ornaments, and Newari
hairstyle, standing against a simple white background", with no category. The app found the dress
name in the prompt.

<br clear="right">

## Results

Three AI raters (a multimodal AI model, three independent runs) rated every image blind: the
images had shuffled names, and the raters did not know the model or the prompt. Each rater used a
checklist of the key parts of each dress and real reference photos. AI raters are not people who
know Nepali dress, so these numbers are a guide, not proof of authenticity.

### v2 against v1

Settings: 512x768, guidance 9, 30 steps, LoRA strength 1.0. Full report: [`results/v2/README.md`](results/v2/README.md).

| Test | v1 | v2 |
| ---- | -- | -- |
| Haku Patasi prompt with the Newar category (8 seeds) | 2.42 | **3.96** (black sari with red border in 100%, generic 0%) |
| Haku Patasi prompt with no category (8 seeds) | 1.12 | 1.88 |
| 6 dresses with training photos (6 seeds each) | 2.24 | **2.91** (no dress clearly worse; the score of Chaubandi Cholo rose clearly) |

- With the Newar category, v2 is close to the target of 4.0 of 5. With no category, the plain prompt
  does not bring the dress. The app closes this gap: it finds the dress name in the prompt and adds
  the category.
- Paired over the same seeds, v2 is better than v1 on the Haku Patasi prompt (Wilcoxon p = 0.008
  with the category, p = 0.016 without).
- Weak spots: Daura Suruwal (6 training photos) still shows Western suits. Dhaka topi images often
  cut off the cap. The 4 dresses without training photos (Sari with Dhaka cholo, Gurung, Sherpa, Limbu)
  were not in this test, so we do not know how v2 changed them.

<details>
<summary>All 8 seeds of the Haku Patasi test, v1 and v2</summary>

<br>

![Contact sheet: the Haku Patasi prompt with the Newar category, 8 seeds per row, v1 in the top row and v2 in the lower rows](results/v2/sheets/t1_newar.jpg)

The same Haku Patasi prompt with the Newar category, 8 seeds per row. Top row: v1 (2.42 of 5).
Row 2: v2 at strength 1.0 (3.96 of 5, a black sari with a red border in every image). Rows 3 to 5:
v2 at strength 1.25 and the step-1000 checkpoint of v2 (3.83 to 3.92 of 5).

</details>

### Fast mode and newer base models

A second blind test (13 December 2026, 7 prompts x 3 seeds, 3 AI raters) compared the app with
Fast mode and with two newer base models that got **no training on this project's photos**. Full report:
[`results/benchmarks_2026-12-13/`](results/benchmarks_2026-12-13/README.md).

| Setup | Authentic, AI raters (1 to 5) | Seconds per image on a T4 | Against the 30-step app (same prompt and seed) |
| ----- | ------------------ | ------------------------- | ---------------------------------------------- |
| [Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo), no training | **3.49** | does not fit a T4 (diffusers) | +0.81 (p = 0.001) |
| [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), no training | 3.22 | 20.9 (768x1152) | +0.54 (p = 0.11, not clear) |
| SD 1.5 + v2, **Fast mode** (Hyper-SD, 8 steps) | 3.03 | **2.5** | +0.35 (p = 0.005) |
| SD 1.5 + v2, Standard mode (30 steps) | 2.68 | 7.0 | |

- Fast mode is now the app default. It is faster and, in this test, also scored higher.
- FLUX.2 klein 4B fits a T4 and has an Apache 2.0 licence. Against Fast mode, its mean score is only
  0.19 higher, with a paired 95% interval of -0.33 to +0.75. This is not a clear difference. It scored
  higher on Daura Suruwal and Dhaka topi, and lower on Gunyu Cholo and Chaubandi Cholo. All four have
  few training photos. A klein LoRA trained on this project's photos is the next step.
- This test is small (21 images per setup). The newer models made larger images (768x1152).

<details>
<summary>Seed 22 of all four setups</summary>

<br>

![Rows: Standard mode, Fast mode, FLUX.2 klein 4B, Z-Image Turbo. Columns: the 7 prompts. Blind score under each image](results/benchmarks_2026-12-13/compare_seed22.jpg)

</details>

### v1 (first fine-tuning) against the base model and the original LoRA

| Model | CLIP score | Correct category (CLIP) | Similarity to real photos | Authentic, blind (1 to 5) |
| ----- | ---------- | ----------------------- | ------------------------- | ------------------------- |
| Base SD 1.5 | 28.2 | 60.0% | 0.742 | **2.27** |
| Original Nepal LoRA | 26.0 | 53.3% | 0.618 | 1.37 |
| v1 (ours) | **29.5** | **73.3%** | **0.752** | 2.24 |

v1 repaired the original LoRA: better on 24 of 30 image pairs (p < 0.0001). v1 was not clearly
better than the base model (p = 0.68). The CLIP scores made the gain look larger than it was.
Details: [`results/blind_review/`](results/blind_review/).

### What changed in v2

A test of the Haku Patasi prompt ([`results/haku_patasi_test/`](results/haku_patasi_test/README.md))
found three probable causes of generic images in v1. Prompt tuning alone stopped at 2.92 of 5. v2 changed
all three together, so we do not know the effect of each one.

1. **Captions:** the captions said "a person in traditional Newar dress" for men and women. v2
   captions name the person and each garment item, with the item name first.
2. **Framing:** v1 training cut a 512x512 square from the middle of tall photos, so heads, feet and
   the red hem were lost. v2 trains each image in the size group nearest its shape.
3. **Text encoder:** v1 trained only the UNet, so its text part did not learn the dress names. v2 adds
   a new text-encoder adapter.

The v2 UNet adapter starts from the learned weights of v1, and the notebook checks all 256 tensors.
Design: [`docs/retraining/2026-12-12-retraining-design.md`](docs/retraining/2026-12-12-retraining-design.md).

## How the project works

| Stage | Work | Output in the project folder (`MyDrive/nepali_dress_lora/` with `USE_DRIVE = True`) |
| ----- | ---- | ------------------------------------------------------ |
| 1 | Download and inspect the existing Nepal LoRA | `original_lora/` (preserved copy and SHA-256 manifest), `reports/stage1_inspection.json` |
| 2 | Test its images (base model against the original LoRA, same seeds) | `eval/stage2/`, `eval/stage2_metrics.csv` |
| 3 | Collect dress images (Kaggle set, Wikimedia Commons, your own photos) | `dataset/raw/<category>/`, `dataset/sources.csv` |
| 4 | Clean, sort, caption, hold-out split | `dataset/processed/`, `dataset/captions.csv`, `dataset/holdout/` |
| 5 | v1: continue training from the learned weights | `checkpoints/`, `finetuned_lora/` |
| 6 | Evaluate (CLIP measures and a blind review sheet) | `eval/stage6/`, `eval/blind_review/` |
| 7 | v2: new captions, size groups, text-encoder adapter | `dataset/captions_v2.csv`, `checkpoints_v2/`, `finetuned_lora_v2/` |
| 8 | Gradio app (the cell after Quick start) | a public `gradio.live` link |

The notebook order is: Setup 1 to 3, Quick start, the app (Stage 8), then Stages 1 to 7. This order
makes "Run all" a quick start.

### Full pipeline: train it yourself

1. In Setup 2, set `RUN_FULL_PIPELINE = True` (without it, the stages do not start) and
   `USE_DRIVE = True`. Then the notebook keeps all files on Google Drive, in
   `MyDrive/nepali_dress_lora/`, and Colab asks for access to your Drive.
2. Run Setup 1, Setup 2 and Setup 3. Skip the Quick start cell and the app cell.
3. Run Stages 1 to 7 in order, one cell at a time.
4. After Stage 7, run the app cell. It uses your own LoRAs first. The released LoRAs are in a separate folder
   (`released_lora/`), so they never replace yours.

A free Colab T4 needs about 35 minutes for Stage 5 and about 85 minutes for Stage 7. Stages 2, 4
and 6 also need GPU time.

All stages are restart-safe. After a runtime stop, run the setup cells again and continue:

- Stage 1 verifies the saved LoRA. Stage 3 skips images that it already downloaded.
- Stage 4 and Stage 7a reuse cleaned images and captions while their inputs do not change.
- Stages 5 and 7 continue from the last checkpoint, or skip a finished run. Each run has its own folder
  with a fingerprint of the images, captions, start weights and settings. A run continues only if the
  fingerprint is the same. The sample order and the random numbers continue too.
- Stages 2 and 6 make only the images that are missing or that have another prompt, seed or LoRA. The
  blind review sheet is never overwritten.
- To do a stage again on purpose, set `FORCE_STAGE4`, `FORCE_RETRAIN`, `FORCE_RETRAIN_V2` or
  `FORCE_NEW_BLIND_REVIEW` to `True`. A forced training starts from the parent LoRA in a new folder, and
  the older result moves to `previous/`.

### Dataset (Stage 3)

Put your own photos in `MyDrive/nepali_dress_lora/dataset/raw/<category>/` (with
`USE_DRIVE = True`). The folder name must be
a key of `CATEGORIES`, for example `newar`, `tharu` or `daura_suruwal`. Stage 3 also downloads two
public sources:

1. **Kaggle "Nepali Cultural Dress and Ornaments"**
   ([bimarshakhanal/nepali-cultural-dress-and-ornaments](https://www.kaggle.com/datasets/bimarshakhanal/nepali-cultural-dress-and-ornaments)),
   858 images, no account necessary. Its labels name 24 dress and ornament items. The notebook uses
   them to sort the images and to write the captions (for example "haku patasi, nyapu shikha").
2. **Wikimedia Commons:** openly licensed images. Stage 3 downloads scaled copies only, 1 image per
   second, and records the license and author of each image in `dataset/sources.csv`.

The training set has 768 images: Newar 507, Tharu 189, Dhaka topi 31, Chaubandi Cholo 18, Gunyu Cholo
17, Daura Suruwal 6. Sari with Dhaka cholo, Gurung, Sherpa and Limbu have no training images.
For better results, add 30 to 100 photos for each dress.

The [public photo collection](https://huggingface.co/datasets/HFprasha/nepali-traditional-dress)
differs from the 768-image set used to train v2. It includes 91 photos, 63 from Wikimedia Commons
and 28 from Kaggle. We covered the faces we found in those photos. The download also includes
records for 661 other Kaggle photos. The included script can rebuild those photos from your own
copy of the Kaggle zip. A separate list links to the source pages for 74 more photos.

<details>
<summary>Stage 1 findings and the training method</summary>

<br>

- The existing LoRA is for **Stable Diffusion 1.5** (cross-attention width 768), not SDXL. It is rank 8,
  UNet only, with targets `to_q`, `to_k`, `to_v` and `to_out.0` (128 modules, 1.59 M parameters).
- Stage 5 adds an adapter with the same rank and targets, casts it to fp32, and copies the 256 learned
  tensors into it. Training starts only if all 256 tensors match the original file.
- Changes from the original training: no random flip (some garments are not symmetric), Min-SNR loss
  weighting, a cosine learning rate with warm-up, fp16 with fp32 LoRA weights, and a checkpoint every
  250 steps.
- v2 keeps the rank-8 UNet adapter and starts it from the v1 weights. It adds a new rank-8 adapter on
  the CLIP text encoder. Learning rates: 1e-4 for the UNet, 5e-5 for the text encoder. 1500 steps
  with gradient accumulation 4.

</details>

## Run the app outside Colab

Copies of the trained LoRAs are in `results/finetuned_lora/` (v1) and `results/finetuned_lora_v2/`
(v2). On a Linux machine with an NVIDIA GPU and [uv](https://docs.astral.sh/uv/), from this folder:

```bash
uv run --python 3.13 --with-requirements requirements.txt python tools/prepare_serving.py
NEPALI_SHARE=0 uv run --python 3.13 --with-requirements requirements.txt \
  python tools/run_cells.py nepali_dress_lora.py "# v2 helpers" "import gradio as gr"
```

The first command builds `nepali_dress_lora_work/` and checks the SHA-256 of all LoRA files. The second
command starts the app at http://127.0.0.1:7860. Without `NEPALI_SHARE=0`, it also makes a public
`gradio.live` link. `requirements.txt` has the exact package versions of the tests.

<details>
<summary>On a Colab TPU VM (tested on a TPU v5e-1)</summary>

<br>

`torch_xla` 2.9 needs PyTorch 2.9, so use a separate environment. The Colab VM has no Cloud TPU
metadata, so set the TPU type in variables:

```bash
uv venv /content/xvenv --python 3.12
uv pip install --python /content/xvenv torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python /content/xvenv "torch_xla[tpu]==2.9.0" diffusers peft transformers accelerate \
  safetensors sentencepiece gradio pandas matplotlib ipython huggingface_hub pillow
export PJRT_DEVICE=TPU TPU_SKIP_MDS_QUERY=1 TPU_ACCELERATOR_TYPE=v5litepod-1 TPU_WORKER_ID=0 \
  TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_HOST_BOUNDS=1,1,1 TPU_CHIPS_PER_HOST_BOUNDS=1,1,1
/content/xvenv/bin/python tools/prepare_serving.py
PYTHONUNBUFFERED=1 NEPALI_DEVICE=xla /content/xvenv/bin/python tools/run_cells.py nepali_dress_lora.py \
  "# v2 helpers" "import gradio as gr"
```

With `NEPALI_DEVICE=xla`, the TPU makes the images in bfloat16. The seed generator and the Nepali
translation run on the CPU. The first image for each model and size is slow, because the TPU compiles
the graph (about 6 minutes in the test). After that, an image took about 30 seconds. A T4 GPU is
faster for this project (about 8.5 seconds).

</details>

## Repository layout

| Path | Contents |
| ---- | -------- |
| `nepali_dress_lora.ipynb` | The notebook (open it in Colab). |
| `nepali_dress_lora.py` | The same notebook as `# %%` cells. Convert with `jupytext --to ipynb nepali_dress_lora.py`. |
| `results/finetuned_lora/`, `results/finetuned_lora_v2/` | The trained v1 and v2 LoRAs, with their training configuration and loss log. |
| `results/v2/` | The v2 report, blind ratings, contact sheets, validation images and test scripts. |
| `results/haku_patasi_test/` | The prompt test that led to v2. |
| `results/benchmarks_2026-12-13/` | The test of Fast mode and of newer base models (ratings, speeds, scripts). |
| `results/blind_review/` | The blind review of v1. |
| `docs/retraining/` | The v2 design. |
| `assets/` | The images in this README (web-sized copies of test images). |
| `tools/run_cells.py` | Runs chosen notebook cells as a background job (for long stages and the app). |
| `tools/prepare_serving.py` | Prepares a machine outside Colab to run the app. |
| `tools/check_notebook.py` | Checks that the notebook equals the script, and that all imports exist in the pinned packages. |
| `requirements.txt` | The exact package versions of the tests. |
| `tests/` | Tests of the helpers, the app (with a stand-in for the model, no GPU) and the cell runner. |

Fast tests: `uv run --with pytest pytest tests`. All tests, with the app and the training helpers:
`uv run --python 3.13 --with-requirements requirements.txt --with pytest pytest tests`. GitHub Actions
runs all of them for each push.

## Licenses and credits

- **Code:** MIT License, see [`LICENSE`](LICENSE).
- **LoRA weights** (`results/finetuned_lora/`, `results/finetuned_lora_v2/`): these are derivatives of
  [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) and of
  [`sushan98/nepal-lora-test`](https://huggingface.co/sushan98/nepal-lora-test). Both use the
  CreativeML Open RAIL-M license. The weights in this repository use the same license, see
  [`LICENSE-MODEL`](LICENSE-MODEL). Its use restrictions (Attachment A) apply to the weights and to
  their use. This project changed the original LoRA by further training.
- **Training photos:** v2 used photos from the Kaggle dataset
  [bimarshakhanal/nepali-cultural-dress-and-ornaments][kaggle-dress]. The Kaggle page lists the MIT
  license. Of the 858 image files in the Kaggle zip, 725 name `photosnepal.com` as the copyright
  holder in their metadata. The public Hugging Face collection *Nepali traditional dress photos*
  leaves out images whose originals carry that notice. It includes records for 602 of those photos
  and 59 others with confirmed or possible watermarks. Only 28 Kaggle photos are included as images.
  We found no ownership notices or watermarks on those 28, and their rights remain unclear.
  The contact sheets in `results/v2/haku_review_sheets/` show photos from the Kaggle dataset.
  If you hold the rights to a photo in those sheets and want it removed, open an issue on GitHub.
- **Wikimedia Commons images:** Stage 3 records the license and author of each image in
  `dataset/sources.csv`. The raters used these Commons photos as references (they are not in this
  repository): [Haku patasi.jpg](https://commons.wikimedia.org/wiki/File:Haku_patasi.jpg) (CC BY-SA 3.0),
  [Haku Patasi 01](https://commons.wikimedia.org/wiki/File:Women_wearinhg_tradtional_Newari_dress_-_Haku_Patasi_01.jpg)
  and [Haku Patasi 02](https://commons.wikimedia.org/wiki/File:Women_wearinhg_tradtional_Newari_dress_-_Haku_Patasi_02.jpg) (CC BY-SA 4.0).
- **Other models that the notebook downloads:**
  [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) for translation
  (CC BY-NC 4.0, **non-commercial use only**),
  [BLIP large](https://huggingface.co/Salesforce/blip-image-captioning-large) for captions
  (BSD-3-Clause), [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) for the
  CLIP measures, and the [Hyper-SD](https://huggingface.co/ByteDance/Hyper-SD) SD 1.5 8-step LoRA
  (ByteDance) for Fast mode. Its licence for SD 1.5 models is the ByteDance OpenRAIL-style licence in
  the `LICENSE.md` of that repository (section "For other SD-related models"), with use restrictions.
  [TAESD](https://huggingface.co/madebyollin/taesd) (MIT) makes the pictures for the step slider.

[kaggle-dress]: https://www.kaggle.com/datasets/bimarshakhanal/nepali-cultural-dress-and-ornaments

## Limits

- The raters are AI models, not people who know Nepali dress. One Nepali reviewer looked at the images:
  Haku Patasi is right, Gunyu Cholo and Chaubandi Cholo are wrong. The AI raters did not find this fault.
  A review by more people from the communities is necessary before any claim of authenticity.
- The data is the main limit: 4 of the 10 dresses have no training photos, and 4 more have 31 or fewer.
- Because of the translation model license and the unclear photo rights, use this project for study
  and non-commercial work only.
