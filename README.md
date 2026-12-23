<h1 align="center">Nepali Traditional Dress Generator</h1>

<p align="center">
  Generate pictures of Nepali traditional dress from English or Nepali prompts.<br>
  The default engine, FLUX.2 klein 4B, draws from a written dress description and uses no adapter.
  Stable Diffusion 1.5 with the v2 LoRA uses less GPU memory and opens faster.
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/Prasha0x0/nepali-dress-lora/blob/main/nepali_dress_lora.ipynb"><img
    src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
  · <a href="https://dress.prashansa.com.np">3D dresses, noise to picture, results and paper</a>
  · <a href="https://huggingface.co/datasets/HFprasha/nepali-traditional-dress">Public photo collection</a>
</p>

<p align="center">
  <img src="assets/klein_haku_patasi_1.jpg" width="140"
    alt="Woman in a black Haku Patasi with a red hem, white sash and white shawl against a plain background">
  <img src="assets/klein_haku_patasi_2.jpg" width="140"
    alt="Woman in a black Haku Patasi with a red hem, white sash and white shawl before carved columns">
  <img src="assets/klein_gunyu_cholo_1.jpg" width="140"
    alt="Woman on a terrace in a red velvet blouse, yellow sash and red floral skirt">
  <img src="assets/klein_gunyu_cholo_2.jpg" width="140"
    alt="Woman in a red velvet blouse, yellow sash and red floral skirt on a mountain road at sunset">
  <img src="assets/klein_bakkhu_1.jpg" width="140"
    alt="Woman holding a kettle in a dark sleeveless Bakkhu over a cream blouse, with stripes in front">
  <br>
  <sub>Unretouched klein images from the blind test. For Haku Patasi and Gunyu Cholo, each pair
  shows the first and 12th images by score out of 24. The Bakkhu image ranked first out of 24.</sub>
</p>

Klein had the highest average dress score for each of the three dresses when the two blind AI ratings
were combined. Klein with the fixed dress description averaged **4.52 out of 5**. The SD 1.5 app
averaged **2.74** with v2 and **3.21** with the unpublished v3 adapter.

> **Dress review.** In December 2026, a Nepali reviewer found the Haku Patasi pictures in the old
> [**v2 gallery**](https://dress.prashansa.com.np/#gallery) correct and the Gunyu Cholo and
> Chaubandi Cholo pictures wrong. The reviewer has **yet to judge the klein pictures above**. Klein
> can draw Haku Patasi as a sewn skirt, give a Bakkhu blouse a pointed shirt collar, or draw the
> apron stripes directly on the robe.

## Results

### Round 1 on Haku Patasi, Gunyu Cholo and Bakkhu

Two AI raters scored how closely each picture matched the requested dress, using a checklist and
real reference photos. Random IDs hid which setup made each picture. Each setup drew one image for
each of 72 prompts. Each dress had 8 English, 8 Nepali and 8 mixed prompts. All 216 images counted.

| Mean dress score (1 to 5) | Present app in test (v2 Fast) | SD 1.5 with v3 | Klein with description |
|---|---:|---:|---:|
| Haku Patasi | 3.06 | 3.63 | **4.46** |
| Gunyu Cholo | 3.00 | 3.50 | **4.75** |
| Bakkhu | 2.17 | 2.52 | **4.35** |
| **All three** | **2.74** | **3.21** | **4.52** |

Klein gained 1.78 points over v2, with a 95% interval of 1.62 to 1.94. The test compared complete
setups. The previous app used shorter phrases at 512x768. Klein used a fixed English description at
640x960. That description and the raters' checklist drew on the same garment research. The scores
therefore reflect both the model and how well it followed the project's description.

- **Dress details.** One rater saw a wrapped sari in only 11 of 24 klein Haku Patasi images, even
  though all 24 had the red hem. The Gunyu Cholo sash sometimes hung like an apron. In 13 of 24
  Bakkhu images, that rater saw a pointed shirt collar. The same rater saw a separate striped apron
  in only 12 of the 24 klein Bakkhu images. The raters disagreed on how often the blouse had the intended crossed collar.
- **Variety.** The fixed description produced much the same outfit each time. For example, klein
  usually drew Gunyu Cholo with a red velvet blouse and a floral skirt. Real outfits vary more.
- **Language.** In round 1, with the earlier translator, klein scored 4.67 for following English
  prompts, 3.65 for Nepali and 3.54 for mixed prompts. A request for a Sherpa grandmother basking
  in the sun produced a picture of a man in a desert. The app now uses the Nepali Prompt
  Translator when it runs on a CUDA GPU. In a separate
  [test of 96 requests](results/translator/README.md), the average score for how well the pictures
  followed the request rose from 2.24 to 3.22 out of 5.
- **Faces.** In a separate blind check of individual faces, one rater marked 12 of 73 v3 faces
  normal and 21 clearly deformed. The same rater found 9 clearly deformed faces with v2 and none
  with klein, though 5 klein faces looked slightly wrong. Both SD 1.5 setups sometimes drew
  someone who looked under 16 when the prompt asked for a woman. The SD 1.5 prompt now asks for
  an adult and its negative prompt excludes children. In a blind check with 36 prompts, one AI
  rater flagged 5 pictures before the change and 1 after because someone in them could look under 16. The average dress
  score went from 4.19 to 4.31 and image quality from 3.69 to 3.81.

Round 1 used klein with a written dress description and no additional training. The SD 1.5 v3
adapter was trained further on 115 checked photos. It passed the dress score rules but failed
the face check. The project did not release it or include it in the app.

Round 2 tested a trained klein adapter, switched on only for Bakkhu. Two AI raters scored fresh
pictures for the same 72 prompts without knowing which setup made them. Across all three dresses,
klein averaged 4.30 out of 5 with the description alone and 4.34 with the adapter enabled for
Bakkhu only. The gain was 0.04 points, with a 95% interval of -0.01 to 0.10. The interval included
zero, so the adapter missed the release rule. The app keeps klein with the written description.
See the [round 1 and 2 report, picture sheets and ratings](results/v3/README.md).

### v2 and klein side by side

Both columns use the same English prompt in each row, and each number is the mean dress score from
two blind AI raters on a scale of 1 to 5. For each dress, the eight English test prompts were ranked
by how much the score rose from v2 to klein. The row shows the pair nearest the middle in which both
pictures clearly show adult women.

<table>
  <tr>
    <th>Dress and prompt</th><th>v2 Fast</th><th>FLUX.2 klein</th>
  </tr>
  <tr>
    <td width="260"><b>Haku Patasi</b><br><sub>"A middle-aged Newar dancer in haku patasi and a gold tayo necklace, pausing with one heel raised."</sub></td>
    <td align="center"><img src="assets/pair_v2_haku_patasi.jpg" width="200"
      alt="A woman wears a large gold pendant and white cloth edged in red draped across a black outfit"><br><sub>3.0 of 5</sub></td>
    <td align="center"><img src="assets/pair_klein_haku_patasi.jpg" width="200"
      alt="A barefoot woman lifts one foot, with a white shawl falling beside her black wrap and bright red hem"><br><sub>4.0 of 5</sub></td>
  </tr>
  <tr>
    <td width="260"><b>Gunyu Cholo</b><br><sub>"Side view of a woman pouring tea at a trail stop in gunyu cholo, the ties of her chaubandi cholo visible."</sub></td>
    <td align="center"><img src="assets/pair_v2_gunyu_cholo.jpg" width="200"
      alt="A woman in profile holds yellow cups beside a metal kettle, with a red patterned cloth wrapped around her hips"><br><sub>4.0 of 5</sub></td>
    <td align="center"><img src="assets/pair_klein_gunyu_cholo.jpg" width="200"
      alt="A woman tips a small metal pot, with red blouse ties visible above a wide yellow sash and a floral wrap"><br><sub>5.0 of 5</sub></td>
  </tr>
  <tr>
    <td width="260"><b>Bakkhu</b><br><sub>"Full-length studio portrait of a woman in silk bakkhu with a striped pangden and a coral necklace. Use a plain warm background."</sub></td>
    <td align="center"><img src="assets/pair_v2_bakkhu.jpg" width="200"
      alt="An older woman sits with her hands clasped, wearing a white cap, a bright blue top and orange cloth across her lap"><br><sub>2.0 of 5</sub></td>
    <td align="center"><img src="assets/pair_klein_bakkhu.jpg" width="200"
      alt="A woman stands against a warm brown background in a pale blouse and a dark brocade robe with horizontal stripes across its lower front"><br><sub>4.0 of 5</sub></td>
  </tr>
</table>

Stable Diffusion 1.5 used the v2 adapter in Fast mode, while FLUX.2 klein 4B used a written dress
description and no adapter. The picture sizes also differed, and no Nepali reviewer has judged the
klein pictures yet.

## Quick start in Google Colab

1. Open the notebook with the Colab badge above. If needed, select
   **Runtime > Change runtime type > T4 GPU**.
2. Leave `APP_ENGINE = "klein"` in Setup 2 for the default engine. For the lighter SD 1.5 engine
   with v2, set `APP_ENGINE = "sd15"` before running the notebook.
3. Select **Runtime > Run all**. If Colab shows its warning for a notebook from GitHub, select
   **Run anyway**. Open the `gradio.live` link in the app cell, or use the app below the cell.
4. Describe a picture, such as "A woman in Haku Patasi in a brick courtyard in Bhaktapur."
   Select **Generate**. English prompts work as soon as the app opens. The Nepali translator
   loads after its 5 GB download and is ready some minutes later. The app tells you if it is
   still loading. The exact time on a T4 was not measured.

**Run all never starts training.** The app needs no login or Google Drive. Anyone with the public
link can use it while the app cell runs. To require a login, set `APP_PASSWORD` in Setup 2. The
default username is `friend`. The app makes one image at a time and queues up to 20 requests.
If Colab has no GPU available, the notebook stops with a message. Try again later.

### Speed and GPU memory

These times were measured on a Colab T4 with an empty model cache. The startup times include the
model downloads and assume the packages are already installed.

| Engine | Time until the app opens | Time for one picture | Peak GPU memory |
|---|---|---|---:|
| Klein, 4 steps | 332 s (about 5.5 min) | 5 s at 512x768, 8 s at 768x768, 12 to 13 s at 640x960 | 13.4 GiB |
| SD 1.5 with v2 | 54 s (about 1 min) | 4 to 6 s in Fast mode, 9 to 14 s in Standard mode at 512x768 | 5.8 GiB |

These timings are for the earlier app. On an L40S, the new translator took 5.8 seconds per request
on average, including transfers. With a T4 memory limit on a larger GPU, the klein app's peak GPU
memory fell from 13.4 to 12.8 GiB.

## What the app does

- **Choose a dress or name it in the prompt.** With **Find it in my prompt**, the app looks for
  the dress name and shows which dress it found. If you name two different dresses, it asks you to
  choose one. Round 1 tested Haku Patasi, Gunyu Cholo and Bakkhu.
- **Choose colors.** Your colors take priority over the defaults in the dress description. For
  example, "a blue gunyu cholo with a white blouse" gives the skirt and blouse separate colors.
  The app shows the full English prompt it sends to the image model.
- **Write in English, Nepali, romanized Nepali or a mix.** Try "हाकु पटासी लगाएकी महिला",
  "haku patasi lagayeki mahila" or "a woman in हाकु पटासी". On a GPU, both engines use the
  [Nepali Prompt Translator][translator] to turn requests with Nepali words into English. A
  glossary protects dress and ornament names, including spellings such as *gunyo cholo* and
  *bakhu*. Check the English prompt in the app and reword it if the scene has changed.
- **Watch the image form.** The model starts from random noise. Watch the steps live, then move
  the slider from step 0 to the finished picture. Both engines use the SD 1.5 safety checker.
  If the checker blocks a picture or a step, the app hides it.
- **Set the size and seed.** Klein defaults to 640x960 and uses 4 steps. A seed lets you repeat
  the same starting noise.

### SD 1.5 settings

- **Model.** Choose base SD 1.5, the [original Nepal LoRA][nepal-lora], v1 or v2. This engine
  defaults to v2 at strength 1.0 and 512x768. It can use a negative prompt for each dress.
  The v1 and v2 training sets had no Bakkhu photos.
- **Mode.** Fast mode adds the [Hyper-SD adapter][hyper-sd] and uses 8 steps with guidance 5.
  Standard uses the v2 test settings of 30 steps and guidance 9. Fast is the SD 1.5 default.
- **Compare models.** Generate pictures side by side with the same prompt and seed across the
  SD 1.5 model choices.

## Earlier results

The earlier blind tests used three independent runs of a multimodal AI model. The raters saw
shuffled images, garment checklists and real reference photos. The model names and prompts were
hidden.

### v2 against v1

Both versions used 512x768, guidance 9, 30 steps and LoRA strength 1.0.
See the [full v2 report](results/v2/README.md).

| Test | v1 | v2 |
|---|---:|---:|
| Haku Patasi with the Newar category (8 seeds) | 2.42 | **3.96** |
| Haku Patasi with no category (8 seeds) | 1.12 | 1.88 |
| Six dresses with training photos (6 seeds each) | 2.24 | **2.91** |

- With the Newar category, every v2 image had a black sari with a red border. The raters called
  none generic. The mean was close to the target of 4.0. The plain prompt scored lower, which led
  the app to look for a dress name and add its category description.
- On the same seeds, v2 scored higher for Haku Patasi with the category (Wilcoxon p = 0.008) and
  without it (p = 0.016). Across the six dresses, Chaubandi Cholo showed a clear gain in AI scores.
  No dress showed a clear decline.
- Daura Suruwal had six training photos and v2 still drew Western suits. The frame often cut off
  the Dhaka topi. The test omitted the four categories with no training photos (Sari with Dhaka
  cholo, Gurung, Sherpa and Limbu).

<details>
<summary>Older comparison of v1 and v2</summary>

The project trained v1 by continuing the [original Nepal LoRA][nepal-lora] on photos of Nepali
dress. Training v2 continued from v1. Each column below uses the same prompt and seed for both
versions. The number under each image is the mean blind AI score out of 5.

<table>
  <tr>
    <th></th><th>Haku Patasi</th><th>Chaubandi Cholo</th><th>Gunyu Cholo</th><th>Dhaka topi</th>
  </tr>
  <tr>
    <th>v1</th>
    <td align="center"><img src="assets/cmp_v1_haku_patasi.jpg" width="160"
      alt="Black sari and heavy necklaces, with no red border or shawl"><br><sub>2.3 of 5</sub></td>
    <td align="center"><img src="assets/cmp_v1_chaubandi_cholo.jpg" width="160"
      alt="White shirt, scarf and blue skirt"><br><sub>2.0 of 5</sub></td>
    <td align="center"><img src="assets/cmp_v1_gunyu_cholo.jpg" width="160"
      alt="Plain red sari"><br><sub>2.0 of 5</sub></td>
    <td align="center"><img src="assets/cmp_v1_dhaka_topi.jpg" width="160"
      alt="Close-up of a plain dark cap"><br><sub>1.7 of 5</sub></td>
  </tr>
  <tr>
    <th>v2</th>
    <td align="center"><img src="assets/cmp_v2_haku_patasi.jpg" width="160"
      alt="Full-length view of a black sari with red borders"><br><sub>4.3 of 5</sub></td>
    <td align="center"><img src="assets/cmp_v2_chaubandi_cholo.jpg" width="160"
      alt="Patterned blouse with red waist sash"><br><sub>4.0 of 5</sub></td>
    <td align="center"><img src="assets/cmp_v2_gunyu_cholo.jpg" width="160"
      alt="Red blouse and wrap in the image for the Gunyu Cholo prompt"><br><sub>4.0 of 5</sub></td>
    <td align="center"><img src="assets/cmp_v2_dhaka_topi.jpg" width="160"
      alt="Man in a patterned Dhaka topi"><br><sub>4.0 of 5</sub></td>
  </tr>
</table>

These four pairs were chosen for their large score gains. The gain across all seeds was smaller.
The AI raters gave v2 a 4.0 in both the Chaubandi Cholo and Gunyu Cholo examples. They missed the
errors the Nepali reviewer found in the old gallery.

</details>

<details>
<summary>All 8 seeds of the Haku Patasi test, v1 and v2</summary>

<br>

![Haku Patasi with the Newar category, eight seeds per row, v1 above v2](results/v2/sheets/t1_newar.jpg)

The first row shows v1 (2.42 of 5). The second shows v2 at strength 1.0 (3.96 of 5). Rows 3 to 5
show v2 at strength 1.25 and the step-1000 checkpoint (3.83 to 3.92 of 5).

</details>

### Fast mode and newer base models

On December 13, 2026, a blind test compared the two SD 1.5 modes with two newer base models.
Neither newer model trained on the project's photos. The benchmark used 7 prompts, 3 seeds and
3 blind AI ratings per image. The times below are from that benchmark.
See the [benchmark report](results/benchmarks_2026-12-13/README.md).

| Setup | Dress score (1 to 5) | Seconds per image on a T4 | Gain over Standard, same prompts and seeds |
|---|---:|---|---|
| [Z-Image Turbo][z-image] | **3.49** | Did not fit with diffusers | +0.81 (p = 0.001) |
| [FLUX.2 klein 4B][klein] | 3.22 | 20.9 at 768x1152 | +0.54 (p = 0.11) |
| SD 1.5 + v2, Fast (8 steps) | 3.03 | **2.5** | +0.35 (p = 0.005) |
| SD 1.5 + v2, Standard (30 steps) | 2.68 | 7.0 | Baseline |

Fast mode was about three times faster than Standard in this test and scored higher. Klein scored
0.19 points above Fast. The paired 95% interval ran from -0.33 to +0.75, so the difference was
unclear. Klein scored higher on Daura Suruwal and Dhaka topi and lower on Gunyu Cholo and
Chaubandi Cholo. All four had few SD 1.5 training photos. The test had 21 images per setup, and
the newer models made larger images (768x1152).

<details>
<summary>Seed 22 of all four setups</summary>

<br>

![Seven prompts across four rows: Standard, Fast, klein and Z-Image Turbo, with blind scores][seed22]

</details>

### v1 (first fine-tuning) against the base model and the original LoRA

| Model | CLIP score | Correct category (CLIP) | Similarity to real photos | Blind dress score (1 to 5) |
|---|---:|---:|---:|---:|
| Base SD 1.5 | 28.2 | 60.0% | 0.742 | **2.27** |
| Original Nepal LoRA | 26.0 | 53.3% | 0.618 | 1.37 |
| v1 | **29.5** | **73.3%** | **0.752** | 2.24 |

The raters preferred v1 to the original LoRA on 24 of 30 image pairs (p < 0.0001). The blind
scores showed no clear gain over base SD 1.5 (p = 0.68). CLIP scores suggested a larger gain.
See the [v1 blind review](results/blind_review/).

### What changed in v2

In the [Haku Patasi prompt test](results/haku_patasi_test/README.md), prompt tuning alone reached
2.92 of 5 with v1. Three changes followed. The project tested them together, so the individual
effects are unknown.

1. **Captions.** The v1 captions used "a person in traditional Newar dress" for both men and
   women. The v2 captions name the person and each garment, with the item name first.
2. **Framing.** The v1 training crop took a 512x512 square from the middle of tall photos. That
   often cut off heads, feet and the red hem. Stage 7 groups images by shape before cropping.
3. **Text encoder.** The v1 run trained only the UNet adapter. The v2 run added a text-encoder
   adapter so the model could also learn the dress names in captions.

The notebook checks all 256 tensors when it loads the v1 UNet adapter for v2 training.
See the [v2 training design](docs/retraining/2026-12-12-retraining-design.md).

## How the project works

The notebook contains the app and the original SD 1.5 training stages. The newer training and test
scripts are in [training/](training/). Their results are in [results/v3/](results/v3/README.md).

| Stage | Work | Output in the project folder |
|---|---|---|
| 1 | Download and inspect the original Nepal LoRA | `original_lora/` with SHA-256 manifest, `reports/stage1_inspection.json` |
| 2 | Compare base SD 1.5 and the original LoRA on the same seeds | `eval/stage2/`, `eval/stage2_metrics.csv` |
| 3 | Collect dress photos | `dataset/raw/<category>/`, `dataset/sources.csv` |
| 4 | Clean, sort, caption and set aside reference photos | `dataset/processed/`, `dataset/captions.csv`, `dataset/holdout/` |
| 5 | Train v1 from the original LoRA weights | `checkpoints/`, `finetuned_lora/` |
| 6 | Evaluate with CLIP and a blind review sheet | `eval/stage6/`, `eval/blind_review/` |
| 7 | Train v2 with new captions, size groups and a text-encoder adapter | `dataset/captions_v2.csv`, `checkpoints_v2/`, `finetuned_lora_v2/` |
| 8 | Run the Gradio app | A public `gradio.live` link in Colab |

The notebook opens with Setup 1 to 3, Quick start and the app (Stage 8). Stages 1 to 7 follow.

### Full pipeline for training v1 and v2

1. In Setup 2, set `RUN_FULL_PIPELINE = True`, `USE_DRIVE = True` and `APP_ENGINE = "sd15"`.
   Colab asks for Drive access and saves the files in `MyDrive/nepali_dress_lora/`.
2. Run Setup 1, 2 and 3. Skip Quick start and the app cell.
3. Run Stages 1 to 7 in order, one cell at a time.
4. Run the app cell after Stage 7. The SD 1.5 engine uses your completed LoRAs first.
   The downloaded releases go in a separate `released_lora/` folder.

On a free Colab T4, Stage 5 takes about 35 minutes and Stage 7 takes about 85 minutes.
Stages 2, 4 and 6 also need GPU time. After a runtime stops, run the setup cells again to continue.

- Stage 1 verifies the saved LoRA. Stage 3 skips existing downloads.
- Stages 4 and 7a reuse cleaned images and captions when their inputs match.
- Stages 5 and 7 skip finished runs or resume from a checkpoint. Each run records a fingerprint
  of the images, captions, starting weights and settings. A matching run resumes with the saved
  sample order and random number state.
- Stages 2 and 6 reuse images whose records match the generation settings. By default, Stage 6
  keeps an existing blind review sheet.
- To repeat work, use `FORCE_STAGE4`, `FORCE_RETRAIN`, `FORCE_RETRAIN_V2` or
  `FORCE_NEW_BLIND_REVIEW` for the relevant stage. Forced training starts from the parent LoRA in
  a new run folder. The previous trained weights go in `previous/`. Forcing a new blind review
  replaces the rating sheet.

### Dataset (Stage 3)

With `USE_DRIVE = True`, put your photos in `MyDrive/nepali_dress_lora/dataset/raw/<category>/`.
Use a folder name from `CATEGORIES`, such as `newar`, `tharu` or `daura_suruwal`. Stage 3 also
downloads images from two public sources.

1. The [Nepali Cultural Dress and Ornaments dataset][kaggle] has 858 images. The download needs
   no Kaggle account. Its labels name 24 dress and ornament items. The notebook uses the labels
   to sort images and write captions such as "haku patasi, nyapu shikha".
2. Stage 3 downloads scaled copies from Wikimedia Commons, with a one-second pause per image.
   It records the source, license and author of each image in `dataset/sources.csv`.

The v1 and v2 training set had 768 images. It included 507 Newar, 189 Tharu, 31 Dhaka topi,
18 Chaubandi Cholo, 17 Gunyu Cholo and 6 Daura Suruwal images. Sari with Dhaka cholo, Gurung,
Sherpa and Limbu had none. The collection guide suggests 30 to 100 photos per category.

The [public photo collection](https://huggingface.co/datasets/HFprasha/nepali-traditional-dress)
differs from the 768-image set used to train v2. It includes 91 photos, 63 from Wikimedia Commons
and 28 from Kaggle. We covered the faces we found in those photos. The download also includes
records for 661 other Kaggle photos. The included script can rebuild those photos from your own
copy of the Kaggle zip. A separate list links to the source pages for 74 more photos.

<details>
<summary>Stage 1 findings and the training method</summary>

<br>

- The original LoRA fits SD 1.5. Its cross-attention width is 768. It has a rank-8 UNet adapter
  with targets `to_q`, `to_k`, `to_v` and `to_out.0` (128 modules, 1.59 million parameters).
- Stage 5 adds an adapter with the same rank and targets, casts it to fp32 and copies all 256
  learned tensors into it. Training starts after the notebook verifies every tensor.
- Stage 5 uses Min-SNR loss weighting, a cosine learning rate with warm-up, fp16 with fp32 LoRA
  weights, and a checkpoint every 250 steps. Some garments are asymmetric, so training skips
  random flips.
- Stage 7 keeps the rank-8 UNet adapter and adds a rank-8 adapter to the CLIP text encoder.
  The learning rates are 1e-4 for the UNet and 5e-5 for the text encoder. Training runs for
  1,500 steps with gradient accumulation of 4.

</details>

## Run the app outside Colab

On Linux with an NVIDIA GPU and [uv](https://docs.astral.sh/uv/), run these commands from the
repository folder. Klein needs a CUDA GPU with at least 14 GiB of total memory for the notebook's
GPU check.

```bash
uv run --python 3.13 --with-requirements requirements.txt python tools/prepare_serving.py
NEPALI_SHARE=0 uv run --python 3.13 --with-requirements requirements.txt \
  python tools/run_cells.py nepali_dress_lora.py "# v2 helpers" "import gradio as gr"
```

The first command prepares `nepali_dress_lora_work/` and verifies the LoRA files with SHA-256.
The second starts the app at <http://127.0.0.1:7860>. To use SD 1.5, set `NEPALI_APP_ENGINE=sd15`
on the second command. Omitting `NEPALI_SHARE=0` also creates a public `gradio.live` link.
`requirements.txt` pins the package versions used for the tests.

<details>
<summary>SD 1.5 on a Colab TPU VM (tested on a TPU v5e-1)</summary>

<br>

Use a separate environment for `torch_xla` 2.9 and PyTorch 2.9. The Colab VM lacks Cloud TPU
metadata, so the commands set the TPU type explicitly.

```bash
uv venv /content/xvenv --python 3.12
uv pip install --python /content/xvenv torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python /content/xvenv "torch_xla[tpu]==2.9.0" diffusers peft transformers \
  accelerate safetensors sentencepiece gradio pandas matplotlib ipython huggingface_hub pillow
export PJRT_DEVICE=TPU TPU_SKIP_MDS_QUERY=1 TPU_ACCELERATOR_TYPE=v5litepod-1 TPU_WORKER_ID=0
export TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1
export TPU_HOST_BOUNDS=1,1,1 TPU_CHIPS_PER_HOST_BOUNDS=1,1,1
export NEPALI_APP_ENGINE=sd15
/content/xvenv/bin/python tools/prepare_serving.py
PYTHONUNBUFFERED=1 NEPALI_DEVICE=xla /content/xvenv/bin/python tools/run_cells.py \
  nepali_dress_lora.py "# v2 helpers" "import gradio as gr"
```

The TPU generates SD 1.5 images in bfloat16. The seed generator and translator run on the CPU.
In the TPU test, compiling the first image for a model and size took about 6 minutes. Later images
took about 30 seconds, compared with about 8.5 seconds on a T4 in that test.

</details>

## Repository layout

| Path | Contents |
|---|---|
| `nepali_dress_lora.ipynb` | Colab notebook for the app and the SD 1.5 training stages. |
| `nepali_dress_lora.py` | Notebook source with `# %%` cells. Convert with `jupytext --to ipynb nepali_dress_lora.py`. |
| [site/](site/README.md) | Source and README for the [project site](https://dress.prashansa.com.np), including 3D dresses, noise to picture, results and paper. |
| [site/tools/models/](site/tools/models/) | Scripts for the 3D dress models. |
| [training/](training/) | Training and test scripts, and the scripts for the prompt translator. |
| [results/v3/](results/v3/README.md) | Dress tests from rounds 1 and 2, garment checks, ratings and picture sheets. |
| [results/translator/](results/translator/README.md) | Prompt translator test, translations and blind ratings of texts and pictures. |
| `results/finetuned_lora/`, `results/finetuned_lora_v2/` | Released v1 and v2 LoRAs, training settings and loss logs. |
| `results/v2/` | v2 report, ratings, contact sheets, validation images and test scripts. |
| `results/haku_patasi_test/` | Prompt test that led to v2. |
| `results/benchmarks_2026-12-13/` | Fast mode and newer base model benchmarks, with ratings, times and scripts. |
| `results/blind_review/` | Blind review of v1. |
| `docs/retraining/` | v2 training design. |
| `assets/` | Web-sized images for this README. |
| `tools/run_cells.py` | Runs selected notebook cells, including long stages and the app. |
| `tools/prepare_serving.py` | Prepares a machine outside Colab to run the app. |
| `tools/check_notebook.py` | Checks the notebook against the script and checks imports in the pinned packages. |
| `requirements.txt` | Package versions used for the tests. |
| `tests/` | Tests for the helpers, cell runner and app. The app tests use a stand-in model. |

Run the fast tests with `uv run --with pytest pytest tests`. To include the app and training
helpers, run `uv run --python 3.13 --with-requirements requirements.txt --with pytest pytest tests`.
GitHub Actions runs the full suite on each push.

## Licenses and credits

- **Code.** The project code uses the [MIT License](LICENSE).
- **Klein weights.** [FLUX.2 klein 4B][klein] uses the Apache 2.0 license. The released klein
  engine uses those weights with a written description of the dress.
- **SD 1.5 LoRA weights.** The v1 and v2 adapters are derivatives of [Stable Diffusion 1.5][sd15]
  and the [original Nepal LoRA][nepal-lora]. Both use the CreativeML Open RAIL-M license. The
  project continued training the original LoRA. Its released derivatives use the same license.
  Attachment A lists use restrictions. See [LICENSE-MODEL](LICENSE-MODEL).
- **Translation models.** On a GPU, both engines use the [Nepali Prompt Translator][translator],
  a modified text-only version of [Gemma 4 E4B][gemma]. Both models use Apache 2.0. Without a
  GPU, the app uses [NLLB-200 distilled 600M][nllb-small] for Devanagari only. Its CC BY-NC 4.0
  license allows non-commercial use only.
- **Training photos.** v2 used photos from the Kaggle dataset
  [bimarshakhanal/nepali-cultural-dress-and-ornaments][kaggle]. The Kaggle page lists the MIT
  license. Of the 858 image files in the Kaggle zip, 725 name `photosnepal.com` as the copyright
  holder in their metadata. The public Hugging Face collection *Nepali traditional dress photos*
  leaves out images whose originals carry that notice. It includes records for 602 of those photos
  and 59 others with confirmed or possible watermarks. Only 28 Kaggle photos are included as images.
  We found no ownership notices or watermarks on those 28, and their rights remain unclear.
  The contact sheets in `results/v2/haku_review_sheets/` show photos from the Kaggle dataset.
  If you hold the rights to a photo in those sheets and want it removed, open an issue on GitHub.
- **Wikimedia Commons photos.** Stage 3 records each image's license and author in
  `dataset/sources.csv`. The raters used [Haku patasi.jpg][commons-haku] (CC BY-SA 3.0),
  [Haku Patasi 01][commons-haku-01] and [Haku Patasi 02][commons-haku-02] (both CC BY-SA 4.0)
  as references. Those reference photos are hosted on Commons.
- **Other model downloads.** [BLIP large][blip] (BSD-3-Clause) makes training captions.
  [CLIP ViT-L/14][clip] provides the CLIP measures. SD 1.5 Fast mode uses the [Hyper-SD][hyper-sd]
  8-step LoRA. Its ByteDance OpenRAIL-style license includes use restrictions under "For other
  SD-related models" in that repository's `LICENSE.md`. [TAESD][taesd] (MIT) decodes the SD 1.5
  images for the step slider.

## Limits

The round 1 scores cover three dresses and one seed per prompt. A review by people who know these
dresses is still needed, especially given the errors the AI raters missed in v2. The v1 and v2
training data also had gaps. Four of ten categories had no photos, and four more had 31 or fewer.

With a GPU, the default engine uses Apache 2.0 models for drawing and translation, plus the
SD 1.5 safety checker. Without a GPU, the NLLB translator is for non-commercial use only. The
SD 1.5 adapters use the CreativeML Open RAIL-M license, and the rights to many of their training
photos are unclear. This is not legal advice.

[nepal-lora]: https://huggingface.co/sushan98/nepal-lora-test
[klein]: https://huggingface.co/black-forest-labs/FLUX.2-klein-4B
[sd15]: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5
[z-image]: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo
[seed22]: results/benchmarks_2026-12-13/compare_seed22.jpg
[kaggle]: https://www.kaggle.com/datasets/bimarshakhanal/nepali-cultural-dress-and-ornaments
[commons-haku]: https://commons.wikimedia.org/wiki/File:Haku_patasi.jpg
[commons-haku-01]: https://commons.wikimedia.org/wiki/File:Women_wearinhg_tradtional_Newari_dress_-_Haku_Patasi_01.jpg
[commons-haku-02]: https://commons.wikimedia.org/wiki/File:Women_wearinhg_tradtional_Newari_dress_-_Haku_Patasi_02.jpg
[translator]: https://huggingface.co/HFprasha/nepali-prompt-translator
[gemma]: https://huggingface.co/google/gemma-4-E4B-it
[nllb-small]: https://huggingface.co/facebook/nllb-200-distilled-600M
[blip]: https://huggingface.co/Salesforce/blip-image-captioning-large
[clip]: https://huggingface.co/openai/clip-vit-large-patch14
[hyper-sd]: https://huggingface.co/ByteDance/Hyper-SD
[taesd]: https://huggingface.co/madebyollin/taesd
