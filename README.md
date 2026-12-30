# Nepali Traditional Dress Generator

[![CI](https://github.com/Prasha0x0/nepali-dress-lora/actions/workflows/ci.yml/badge.svg)](https://github.com/Prasha0x0/nepali-dress-lora/actions/workflows/ci.yml)
[![Project site workflow](https://github.com/Prasha0x0/nepali-dress-lora/actions/workflows/site.yml/badge.svg)](https://github.com/Prasha0x0/nepali-dress-lora/actions/workflows/site.yml)
[![Code licence MIT](https://img.shields.io/badge/Code%20licence-MIT-835a15)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)][colab]

[![Still from the opening film on the Nepali dress site](assets/film.jpg)][site]

Generate pictures of Nepali traditional dress from English or Nepali prompts. The default engine, FLUX.2 klein 4B, draws from a written dress description. It uses no adapter. The lighter option, Stable Diffusion 1.5 with the v2 LoRA, opens faster and uses less GPU memory.

[Make a picture in Colab][colab] · [Browse the public photo collection][dataset] · [Read about the translator][translator]

[Project site][site] · [WIA Nepal projects](https://wia.prashansa.com.np) · [Portfolio](https://prashansa.com.np)

## What is on the site

| Page | What you can do |
|---|---|
| [Dress path][site] | Watch the opening film. It starts automatically and lasts about a minute. Scroll to explore Haku Patasi, Gunyu Cholo and Bakkhu in 3D. In **From noise to cloth**, follow real steps saved as klein turned noise into a portrait. |
| [Talk][talk] | Follow the study in 16 slides or download the PDF. |
| [Cloth lab][lab] | Try six activities. In **You be the judge**, score a picture before you see which setup drew it and how the two AI raters scored it. |
| [Paper][paper] | Read the methods, results and limits online or download the paper as a PDF. |
| [About][about] | Find the credits, cite the work or suggest a correction to a picture or passage. |

The picture above is a still from the opening film. Your browser renders the film live with three.js, without a video file. Prashansa Tuladhar made the three dress models in Blender, where scripts cut the garments, simulate how the cloth falls and build the ornaments. The painted landscapes and gallery portraits come from image models.

## Make a picture in Colab

1. [Open the notebook][colab]. If needed, select **Runtime > Change runtime type > T4 GPU**.
2. In Setup 2, leave `APP_ENGINE = "klein"` for the default engine. For SD 1.5 with v2, set `APP_ENGINE = "sd15"` before running the notebook.
3. Select **Runtime > Run all**. If Colab warns that the notebook came from GitHub, select **Run anyway**. Use the app below the app cell or open its `gradio.live` link.
4. Try “A woman in Haku Patasi in a brick courtyard in Bhaktapur.” Select **Generate**. English works as soon as the app opens. The Nepali translator needs a 5 GB download and becomes ready some minutes later. The app tells you while it is loading. Its exact startup time on a T4 was not measured.

**Run all never starts training.** You can use the app without a login or Google Drive. Anyone with the public link can use it while the app cell runs. To require a login, set `APP_PASSWORD` in Setup 2. The default username is `friend`.

The app makes one picture at a time and queues up to 20 requests. If Colab has no GPU available, the notebook stops with a message. Try again later.

### Speed and memory

These figures are observations from individual test runs. The repository has no saved measurement log for them.

These measurements come from the earlier app on a Colab T4. The packages were already installed and the model cache was empty. Startup includes model downloads.

| Engine | Time until the app opens | Time for one picture | Peak GPU memory |
|---|---|---|---:|
| Klein, 4 steps | 332 s (about 5.5 min) | 5 s at 512x768, 8 s at 768x768, 12 to 13 s at 640x960 | 13.4 GiB |
| SD 1.5 with v2 | 54 s (about 1 min) | 4 to 6 s in Fast mode, 9 to 14 s in Standard mode at 512x768 | 5.8 GiB |

On an L40S, the new translator averaged 5.8 seconds per request, including transfers. In a separate test on a larger GPU with a T4 memory limit, the klein app’s peak GPU memory fell from 13.4 to 12.8 GiB.

### Dress, language and picture settings

- **Dress.** Choose a dress or select **Find it in my prompt**. The app shows which name it found. If you name two different dresses, it asks you to choose one. The round 1 tests covered Haku Patasi, Gunyu Cholo and Bakkhu.
- **Colours.** Your colours take priority over the dress description’s defaults. Try “a blue gunyu cholo with a white blouse” to give the skirt and blouse separate colours. The app shows the full English prompt it sends to the image model.
- **Language.** Try “हाकु पटासी लगाएकी महिला”, “haku patasi lagayeki mahila” or “a woman in हाकु पटासी”. On a CUDA GPU, both engines use the [Nepali Prompt Translator][translator] for requests containing Nepali words. A glossary protects dress and ornament names, including spellings such as *gunyo cholo* and *bakhu*. Check the English prompt and reword your request if the scene has changed.
- **Preview.** Watch the picture form live from random noise. Afterwards, move the slider from step 0 to the finished picture. Both engines use the SD 1.5 safety checker. The app hides any picture or step the checker blocks.
- **Size and seed.** Klein defaults to 640x960 and uses 4 steps. Set a seed to repeat the same starting noise.

### SD 1.5 settings

- **Model.** Choose base SD 1.5, the [original Nepal LoRA][nepal-lora], v1 or v2. The default is v2 at strength 1.0 and 512x768. SD 1.5 can use a negative prompt for each dress. Neither the v1 nor the v2 training set had Bakkhu photos.
- **Mode.** Fast is the default. It adds the [Hyper-SD adapter][hyper-sd] and uses 8 steps with guidance 5. Standard uses the v2 test settings of 30 steps and guidance 9.
- **Comparison.** Use the same prompt and seed to compare pictures from the SD 1.5 model choices side by side.

## How well did the models draw the dresses?

Klein with the fixed description scored highest on each of the three dresses in round 1. Across all three, its mean dress score was **4.52 out of 5**, compared with **2.74** for SD 1.5 with v2 and **3.21** for SD 1.5 with the unpublished v3 adapter. These scores combine two blind AI ratings.

<p align="center">
  <img src="assets/klein_haku_patasi_1.jpg" width="140" alt="Woman in a black Haku Patasi with a red hem, white sash and white shawl against a plain background">
  <img src="assets/klein_haku_patasi_2.jpg" width="140" alt="Woman in a black Haku Patasi with a red hem, white sash and white shawl before carved columns">
  <img src="assets/klein_gunyu_cholo_1.jpg" width="140" alt="Woman on a terrace in a red velvet blouse, yellow sash and red floral skirt">
  <img src="assets/klein_gunyu_cholo_2.jpg" width="140" alt="Woman in a red velvet blouse, yellow sash and red floral skirt on a mountain road at sunset">
  <img src="assets/klein_bakkhu_1.jpg" width="140" alt="Woman holding a kettle in a dark sleeveless Bakkhu over a cream blouse, with stripes in front">
  <br>
  <sub>Unretouched klein images from the blind test. The Haku Patasi and Gunyu Cholo pairs show the first and 12th images by dress score out of 24. The Bakkhu image ranked first out of 24.</sub>
</p>

> **Dress review.** In December 2026, a Nepali reviewer found the Haku Patasi pictures in the old [v2 gallery](https://dress.prashansa.com.np/#gallery) correct. The reviewer found errors in the Gunyu Cholo and Chaubandi Cholo pictures. A Nepali review of the klein pictures is still pending.

### Round 1

Each setup made one image for each of 72 prompts. Each dress had 8 English, 8 Nepali and 8 mixed prompts. Each prompt had one seed across setups. Two AI raters scored each picture against a garment checklist and real reference photos. Random IDs hid which setup drew it. All 216 images counted.

| Mean dress score (1 to 5) | SD 1.5 with v2 Fast | SD 1.5 with v3 | Klein with description |
|---|---:|---:|---:|
| Haku Patasi | 3.06 | 3.63 | **4.46** |
| Gunyu Cholo | 3.00 | 3.50 | **4.75** |
| Bakkhu | 2.17 | 2.52 | **4.35** |
| **All three** | **2.74** | **3.21** | **4.52** |

Klein gained 1.78 points over v2, with a 95% interval of 1.62 to 1.94. The test compared complete setups. The previous app used shorter phrases at 512x768. Klein used a fixed English dress description at 640x960, with no additional training. That description and the checklist drew on the same garment research. The scores reflect both the model and how well it followed the project’s description.

| Dress | Details the average score can hide |
|---|---|
| Haku Patasi | One rater saw the red hem in all 24 klein pictures but a wrapped sari in only 11. The others looked like sewn skirts. |
| Gunyu Cholo | The sash sometimes hung like an apron. Klein usually drew a red velvet blouse and a floral skirt. The fixed description produced much the same outfit each time. Real outfits vary more. |
| Bakkhu | One rater saw a pointed shirt collar in 13 of 24 klein pictures and a separate striped apron in only 12 of 24. Klein sometimes drew the stripes on the robe. The raters disagreed on how often the blouse had the intended crossed collar. |

**Following the scene.** With the earlier translator, klein scored 4.67 for following English prompts, 3.65 for Nepali and 3.54 for mixed prompts. A request for a Sherpa grandmother basking in the sun produced a man in a desert. The app now uses the Nepali Prompt Translator on CUDA. In a separate test of 96 requests, the average score for how well pictures followed the request rose from 2.24 to 3.22 out of 5. [Translator test and ratings](results/translator/README.md)

**Faces.** In a separate blind check of individual faces, one rater marked 12 of 73 v3 faces normal and 21 clearly deformed. The same rater found 9 clearly deformed faces with v2 and none with klein, though 5 klein faces looked slightly wrong. The v3 adapter had trained further on 115 checked photos. It passed the dress score rules but failed the face check. The project did not release it or include it in the app.

**Age in SD 1.5 pictures.** Both SD 1.5 setups sometimes drew someone who looked under 16 when the prompt asked for a woman. The prompt now asks for an adult and the negative prompt excludes children. In a blind check with 36 prompts, one AI rater flagged 5 pictures before the change and 1 after because someone could look under 16. The mean dress score went from 4.19 to 4.31 and image quality from 3.69 to 3.81.

### Round 2

Round 2 tested a trained klein adapter, switched on only for Bakkhu. Two AI raters judged fresh pictures for the same 72 prompts without knowing the setups. Within this round, the two setups used identical images for Haku Patasi and Gunyu Cholo.

Across all three dresses, klein averaged 4.30 out of 5 with the description alone and 4.34 with the adapter enabled for Bakkhu. The gain was 0.04 points, with a 95% interval of -0.01 to 0.10. The release rule required the whole interval to be above zero. The app keeps klein with the written description alone. [Round 1 and 2 report, picture sheets and ratings](results/v3/README.md)

### The same English prompt in v2 and klein

For each dress, the project ranked all eight English prompts by the gain in dress score from v2 to klein. Starting at the middle of that ranking, it chose the nearest pair in which both pictures clearly show adult women. Each number is the mean of two blind AI dress ratings out of 5.

<table>
  <tr><th>Dress and prompt</th><th>SD 1.5 with v2 Fast</th><th>FLUX.2 klein 4B</th></tr>
  <tr>
    <td width="260"><b>Haku Patasi</b><br><sub>“A middle-aged Newar dancer in haku patasi and a gold tayo necklace, pausing with one heel raised.”</sub></td>
    <td align="center"><img src="assets/pair_v2_haku_patasi.jpg" width="200" alt="A woman wears a large gold pendant and white cloth edged in red draped across a black outfit"><br><sub>3.0 of 5</sub></td>
    <td align="center"><img src="assets/pair_klein_haku_patasi.jpg" width="200" alt="A barefoot woman lifts one foot, with a white shawl falling beside her black wrap and bright red hem"><br><sub>4.0 of 5</sub></td>
  </tr>
  <tr>
    <td width="260"><b>Gunyu Cholo</b><br><sub>“Side view of a woman pouring tea at a trail stop in gunyu cholo, the ties of her chaubandi cholo visible.”</sub></td>
    <td align="center"><img src="assets/pair_v2_gunyu_cholo.jpg" width="200" alt="A woman in profile holds yellow cups beside a metal kettle, with a red patterned cloth wrapped around her hips"><br><sub>4.0 of 5</sub></td>
    <td align="center"><img src="assets/pair_klein_gunyu_cholo.jpg" width="200" alt="A woman tips a small metal pot, with red blouse ties visible above a wide yellow sash and a floral wrap"><br><sub>5.0 of 5</sub></td>
  </tr>
  <tr>
    <td width="260"><b>Bakkhu</b><br><sub>“Full-length studio portrait of a woman in silk bakkhu with a striped pangden and a coral necklace. Use a plain warm background.”</sub></td>
    <td align="center"><img src="assets/pair_v2_bakkhu.jpg" width="200" alt="An older woman sits with her hands clasped, wearing a white cap, a bright blue top and orange cloth across her lap"><br><sub>2.0 of 5</sub></td>
    <td align="center"><img src="assets/pair_klein_bakkhu.jpg" width="200" alt="A woman stands against a warm brown background in a pale blouse and a dark brocade robe with horizontal stripes across its lower front"><br><sub>4.0 of 5</sub></td>
  </tr>
</table>

SD 1.5 used the v2 adapter in Fast mode at 512x768. Klein used the written description alone at 640x960. These klein pictures still await review by someone who knows the dresses.

## Earlier results

The earlier blind tests used three independent runs of a multimodal AI model. The raters saw shuffled images, garment checklists and real reference photos. The prompts and model names were hidden.

<details>
<summary>v2 against v1, with example pairs and the eight-seed Haku Patasi sheet</summary>

Both versions used 512x768, guidance 9, 30 steps and LoRA strength 1.0. [Full v2 report](results/v2/README.md)

| Test | v1 | v2 |
|---|---:|---:|
| Haku Patasi with the Newar category (8 seeds) | 2.42 | **3.96** |
| Haku Patasi with no category (8 seeds) | 1.12 | 1.88 |
| Six dresses with training photos (6 seeds each) | 2.24 | **2.91** |

With the Newar category, every v2 image had a black sari with a red border. The raters called none generic. The mean was close to the target of 4.0. The plain prompt scored lower. This led the app to look for a dress name and add its category description.

On the same seeds, v2 scored higher for Haku Patasi with the category (Wilcoxon p = 0.008) and without it (p = 0.016). Across the six dresses, Chaubandi Cholo showed a clear gain in AI scores. No dress showed a clear decline.

Daura Suruwal had six training photos. V2 still drew Western suits, and the frame often cut off the Dhaka topi. The test omitted the four categories with no training photos. These were Sari with Dhaka cholo, Gurung, Sherpa and Limbu.

The project trained v1 by continuing the [original Nepal LoRA][nepal-lora] on photos of Nepali dress. Training v2 continued from v1. Each column below uses the same prompt and seed for both versions. Each score is the mean blind AI dress score out of 5.

<table>
  <tr><th>Version</th><th>Haku Patasi</th><th>Chaubandi Cholo</th><th>Gunyu Cholo</th><th>Dhaka topi</th></tr>
  <tr>
    <th>v1</th>
    <td align="center"><img src="assets/cmp_v1_haku_patasi.jpg" width="160" alt="Black sari and heavy necklaces, with no red border or shawl"><br><sub>2.3 of 5</sub></td>
    <td align="center"><img src="assets/cmp_v1_chaubandi_cholo.jpg" width="160" alt="White shirt, scarf and blue skirt"><br><sub>2.0 of 5</sub></td>
    <td align="center"><img src="assets/cmp_v1_gunyu_cholo.jpg" width="160" alt="Plain red sari"><br><sub>2.0 of 5</sub></td>
    <td align="center"><img src="assets/cmp_v1_dhaka_topi.jpg" width="160" alt="Close-up of a plain dark cap"><br><sub>1.7 of 5</sub></td>
  </tr>
  <tr>
    <th>v2</th>
    <td align="center"><img src="assets/cmp_v2_haku_patasi.jpg" width="160" alt="Full-length view of a black sari with red borders"><br><sub>4.3 of 5</sub></td>
    <td align="center"><img src="assets/cmp_v2_chaubandi_cholo.jpg" width="160" alt="Patterned blouse with red waist sash"><br><sub>4.0 of 5</sub></td>
    <td align="center"><img src="assets/cmp_v2_gunyu_cholo.jpg" width="160" alt="Red blouse and wrap in the image for the Gunyu Cholo prompt"><br><sub>4.0 of 5</sub></td>
    <td align="center"><img src="assets/cmp_v2_dhaka_topi.jpg" width="160" alt="Man in a patterned Dhaka topi"><br><sub>4.0 of 5</sub></td>
  </tr>
</table>

The project chose these four pairs for their large score gains. The gain across all seeds was smaller. The AI raters gave v2 a 4.0 for both the Chaubandi Cholo and Gunyu Cholo examples in these pairs. The Nepali reviewer found errors in different portraits from the v2 gallery. Those portraits have no recorded AI scores.

![Haku Patasi with the Newar category, eight seeds per row, v1 above v2](results/v2/sheets/t1_newar.jpg)

The first row shows v1 (2.42 of 5). The second shows v2 at strength 1.0 (3.96 of 5). Rows 3 to 5 show v2 at strength 1.25 and the step-1000 checkpoint (3.83 to 3.92 of 5).

</details>

<details>
<summary>Fast mode and newer base models</summary>

On December 13, 2026, a blind benchmark compared both SD 1.5 modes with two newer base models. Neither newer model had trained on the project’s photos. The benchmark used 7 prompts, 3 seeds and 3 blind AI ratings per image. The times below come from that benchmark. [Benchmark report](results/benchmarks_2026-12-13/README.md)

| Setup | Dress score (1 to 5) | Seconds per image on a T4 | Gain over Standard, same prompts and seeds |
|---|---:|---|---|
| [Z-Image Turbo][z-image] | **3.49** | Did not fit with diffusers | +0.81 (p = 0.001) |
| [FLUX.2 klein 4B][klein] | 3.22 | 20.9 at 768x1152 | +0.54 (p = 0.11) |
| SD 1.5 with v2, Fast (8 steps) | 3.03 | **2.5** | +0.35 (p = 0.005) |
| SD 1.5 with v2, Standard (30 steps) | 2.68 | 7.0 | Baseline |

Fast scored higher than Standard and was about three times faster in this test. Klein scored 0.19 points above Fast. The paired 95% interval ran from -0.33 to +0.75, so the difference was unclear.

Klein scored higher than Fast on Daura Suruwal and Dhaka topi and lower on Gunyu Cholo and Chaubandi Cholo. All four had few SD 1.5 training photos. The test had 21 images per setup. The newer models made larger images at 768x1152.

![Seed 22 for seven prompts across four rows, showing Standard, Fast, klein and Z-Image Turbo with blind scores][seed22]

</details>

<details>
<summary>First fine-tuning run and the changes that led to v2</summary>

| Model | CLIP score | Correct category (CLIP) | Similarity to real photos | Blind dress score (1 to 5) |
|---|---:|---:|---:|---:|
| Base SD 1.5 | 28.2 | 60.0% | 0.742 | **2.27** |
| Original Nepal LoRA | 26.0 | 53.3% | 0.618 | 1.37 |
| v1 | **29.5** | **73.3%** | **0.752** | 2.24 |

The raters preferred v1 to the original LoRA on 24 of 30 image pairs (p < 0.0001). Its blind scores showed no clear gain over base SD 1.5 (p = 0.68). CLIP scores suggested a larger gain. [v1 blind review](results/blind_review/)

In the [Haku Patasi prompt test](results/haku_patasi_test/README.md), prompt tuning alone reached 2.92 out of 5 with v1. Three changes followed. The project tested them together, so their individual effects are unknown.

1. **Captions.** The v1 captions used “a person in traditional Newar dress” for both men and women. The v2 captions name the person and each garment, with the item name first.
2. **Framing.** The v1 crop took a 512x512 square from the middle of tall photos. It often cut off heads, feet and the red hem. Stage 7 groups images by shape before cropping.
3. **Text encoder.** The v1 run trained only the UNet adapter. The v2 run added a text-encoder adapter so the model could also learn the dress names in captions.

The notebook checks all 256 tensors when it loads the v1 UNet adapter for v2 training. [v2 training design](docs/retraining/2026-12-12-retraining-design.md)

</details>

## Run the app outside Colab

On Linux with an NVIDIA GPU and [uv](https://docs.astral.sh/uv/), run these commands from the repository folder. The notebook’s klein GPU check requires a CUDA GPU with at least 14 GiB of total memory.

```bash
uv run --python 3.13 --with-requirements requirements.txt python tools/prepare_serving.py
NEPALI_SHARE=0 uv run --python 3.13 --with-requirements requirements.txt \
  python tools/run_cells.py nepali_dress_lora.py "# v2 helpers" "import gradio as gr"
```

The first command prepares `nepali_dress_lora_work/` and verifies the LoRA files with SHA-256. The second starts the app at <http://127.0.0.1:7860>. To use SD 1.5, set `NEPALI_APP_ENGINE=sd15` on the second command. Omitting `NEPALI_SHARE=0` also creates a public `gradio.live` link. The tests use the package versions pinned in `requirements.txt`.

<details>
<summary>Run SD 1.5 on a Colab TPU VM (tested on a TPU v5e-1)</summary>

Use a separate environment for `torch_xla` 2.9 and PyTorch 2.9. The Colab VM lacks Cloud TPU metadata, so the commands set the TPU type explicitly.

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

The TPU generates SD 1.5 images in bfloat16. The seed generator and translator run on the CPU. In the TPU test, compiling the first image for a model and size took about 6 minutes. Later images took about 30 seconds, compared with about 8.5 seconds on a T4 in that test.

</details>

## Training and reproduction

The notebook contains the app and the original SD 1.5 training stages. It opens with Setup 1 to 3, Quick start and the app (Stage 8). Stages 1 to 7 follow. The newer work has separate [training and test scripts](training/) and a [results report](results/v3/README.md).

| Stage | Work | Output in the project folder |
|---|---|---|
| 1 | Download and inspect the original Nepal LoRA | `original_lora/` with SHA-256 manifest, `reports/stage1_inspection.json` |
| 2 | Compare base SD 1.5 and the original LoRA on the same seeds | `eval/stage2/`, `eval/stage2_metrics.csv` |
| 3 | Collect dress photos | `dataset/raw/<category>/`, `dataset/sources.csv` |
| 4 | Clean, sort and caption photos. Set aside reference photos. | `dataset/processed/`, `dataset/captions.csv`, `dataset/holdout/` |
| 5 | Train v1 from the original LoRA weights | `checkpoints/`, `finetuned_lora/` |
| 6 | Evaluate with CLIP and a blind review sheet | `eval/stage6/`, `eval/blind_review/` |
| 7 | Train v2 with new captions, size groups and a text-encoder adapter | `dataset/captions_v2.csv`, `checkpoints_v2/`, `finetuned_lora_v2/` |
| 8 | Run the Gradio app | A public `gradio.live` link in Colab |

### Train v1 and v2 in Colab

1. In Setup 2, set `RUN_FULL_PIPELINE = True`, `USE_DRIVE = True` and `APP_ENGINE = "sd15"`. Colab asks for Drive access and saves files in `MyDrive/nepali_dress_lora/`.
2. Run Setup 1, 2 and 3. Skip Quick start and the app cell.
3. Run Stages 1 to 7 in order, one cell at a time.
4. After Stage 7, run the app cell. SD 1.5 uses your completed LoRAs first. Downloaded releases go in a separate `released_lora/` folder.

On a free Colab T4, Stage 5 takes about 35 minutes and Stage 7 about 85 minutes. Stages 2, 4 and 6 also need GPU time. If the runtime stops, run the setup cells again to continue.

<details>
<summary>Resume or repeat a stage</summary>

- Stage 1 verifies the saved LoRA. Stage 3 skips existing downloads.
- Stages 4 and 7a reuse cleaned images and captions when their inputs match.
- Stages 5 and 7 skip completed runs or resume from a checkpoint. Each run records a fingerprint of its images, captions, starting weights and settings. A matching run resumes with the saved sample order and random number state.
- Stages 2 and 6 reuse images whose records match the generation settings. Stage 6 keeps an existing blind review sheet by default.
- To repeat work, use `FORCE_STAGE4`, `FORCE_RETRAIN`, `FORCE_RETRAIN_V2` or `FORCE_NEW_BLIND_REVIEW` for the relevant stage. Forced training starts from the parent LoRA in a new run folder. Previous trained weights go in `previous/`. Forcing a new blind review replaces the rating sheet.

</details>

### Photos and captions

With `USE_DRIVE = True`, put your photos in `MyDrive/nepali_dress_lora/dataset/raw/<category>/`. Choose a folder name from `CATEGORIES`, such as `newar`, `tharu` or `daura_suruwal`. The collection guide suggests 30 to 100 photos per category.

Stage 3 also downloads photos from two public sources.

1. The [Nepali Cultural Dress and Ornaments dataset][kaggle] contains 858 images. You can download it without a Kaggle account. Its labels name 24 dress and ornament items. The notebook uses them to sort photos and write captions such as “haku patasi, nyapu shikha”.
2. Stage 3 downloads scaled copies from Wikimedia Commons, with a one-second pause per image. It records each image’s source, licence and author in `dataset/sources.csv`.

The v1 and v2 training set had **768 images**. It included 507 Newar, 189 Tharu, 31 Dhaka topi, 18 Chaubandi Cholo, 17 Gunyu Cholo and 6 Daura Suruwal images. Sari with Dhaka cholo, Gurung, Sherpa and Limbu had none.

The [public photo collection][dataset] differs from the set used to train v2. It contains **91 photos**, with 63 from Wikimedia Commons and 28 from Kaggle. We covered the faces we found in those photos. The download includes records for 661 other Kaggle photos and a script to rebuild them from your own copy of the Kaggle zip. A separate list links to source pages for 74 more photos.

<details>
<summary>Original adapter and training settings</summary>

- **Stage 1.** The original LoRA fits SD 1.5. Its cross-attention width is 768. Its rank-8 UNet adapter targets `to_q`, `to_k`, `to_v` and `to_out.0` across 128 modules, with 1.59 million parameters.
- **Stage 5.** The notebook adds an adapter with the same rank and targets, casts it to fp32 and copies all 256 learned tensors into it. It verifies every tensor before training. The run uses Min-SNR loss weighting, a cosine learning rate with warm-up, fp16 with fp32 LoRA weights, and a checkpoint every 250 steps. It skips random flips because some garments are asymmetric.
- **Stage 7.** The run keeps the rank-8 UNet adapter and adds a rank-8 adapter to the CLIP text encoder. The learning rates are 1e-4 for the UNet and 5e-5 for the text encoder. Training runs for 1,500 steps with gradient accumulation of 4.

</details>

## Repository and tests

<details>
<summary>Where to find the notebook, scripts, models and results</summary>

| Path | Contents |
|---|---|
| `nepali_dress_lora.ipynb` | Colab notebook for the app and the SD 1.5 training stages. |
| `nepali_dress_lora.py` | Notebook source with `# %%` cells. Convert it with `jupytext --to ipynb nepali_dress_lora.py`. |
| [site/](site/README.md) | Source for the [project site][site]. The README explains how to build and test the site. |
| [site/tools/models/](site/tools/models/) | Blender scripts for the three 3D dresses. The [model README](site/tools/models/README.md) gives build instructions and credits. |
| [training/](training/) | Training and test scripts, including the prompt translator scripts. |
| [results/v3/](results/v3/README.md) | Dress tests from rounds 1 and 2, garment checks, ratings and picture sheets. |
| [results/translator/](results/translator/README.md) | Translator test, translations and blind ratings of texts and pictures. |
| `results/finetuned_lora/`, `results/finetuned_lora_v2/` | Released v1 and v2 LoRAs, training settings and loss logs. |
| `results/v2/` | v2 report, ratings, contact sheets, validation images and test scripts. |
| `results/haku_patasi_test/` | Prompt test that led to v2. |
| `results/benchmarks_2026-12-13/` | Fast mode and newer base model benchmarks, with ratings, times and scripts. |
| `results/blind_review/` | Blind review of v1. |
| `docs/retraining/` | v2 training design. |
| `assets/` | Web-sized images for this README, including the opening film still. |
| `tools/run_cells.py` | Runs selected notebook cells, including long stages and the app. |
| `tools/prepare_serving.py` | Prepares a machine outside Colab to run the app. |
| `tools/check_notebook.py` | Checks the notebook against the script and checks imports in the pinned packages. |
| `requirements.txt` | Package versions used for the tests. |
| `tests/` | Tests for the helpers, cell runner and app. The app tests use a stand-in model. |

</details>

To run the fast tests, use this command.

```bash
uv run --with pytest pytest tests
```

To include the app and training helpers, run the full suite.

```bash
uv run --python 3.13 --with-requirements requirements.txt --with pytest pytest tests
```

GitHub Actions runs the full suite on each push.

## Licences and credits

| Component | Credit and terms |
|---|---|
| Project code | [MIT License](LICENSE). |
| 3D dresses | The three Blender dress models use CC BY 4.0. Credit **Prashansa Tuladhar** when you use them. The figure uses a CC0 mesh from **Blender Studio Human Base Meshes 1.4.1**. [3D model credits](site/tools/models/README.md) |
| Klein weights | [FLUX.2 klein 4B][klein] uses Apache 2.0. The released klein engine uses those weights with a written dress description. |
| SD 1.5 LoRA weights | The v1 and v2 adapters derive from [Stable Diffusion 1.5][sd15] and the [original Nepal LoRA][nepal-lora]. Both parent models use CreativeML Open RAIL-M. The project continued training the original LoRA and released its derivatives under the same licence. Attachment A lists use restrictions. See [LICENSE-MODEL](LICENSE-MODEL). |
| GPU translation | Both engines use the [Nepali Prompt Translator][translator], a modified text-only version of [Gemma 4 E4B][gemma]. Both use Apache 2.0. |
| Translation without a GPU | The app uses [NLLB-200 distilled 600M][nllb-small] for Devanagari only. Its CC BY-NC 4.0 licence permits non-commercial use only. |
| Captioning and evaluation | [BLIP large][blip] (BSD-3-Clause) makes training captions. [CLIP ViT-L/14][clip] provides the CLIP measures. |
| SD 1.5 Fast mode | The [Hyper-SD][hyper-sd] 8-step LoRA uses a ByteDance OpenRAIL-style licence. Its `LICENSE.md` lists use restrictions under “For other SD-related models”. |
| SD 1.5 step slider | [TAESD][taesd] (MIT) decodes the images for the slider. |

### Training-photo rights

V2 used photos from [bimarshakhanal/nepali-cultural-dress-and-ornaments][kaggle]. The Kaggle page lists MIT. Of the 858 image files in the zip, 725 name `photosnepal.com` as the copyright holder in their metadata.

The public Hugging Face collection [*Nepali traditional dress photos*][dataset] leaves out images whose originals carry that notice. It includes records for 602 of those photos and 59 others with confirmed or possible watermarks. Only 28 Kaggle photos are included as images. We found no ownership notices or watermarks on those 28. Their rights remain unclear.

The contact sheets in `results/v2/haku_review_sheets/` show photos from Kaggle. If you hold the rights to a photo in those sheets and would like it removed, [open a GitHub issue](https://github.com/Prasha0x0/nepali-dress-lora/issues).

### Wikimedia Commons references

Stage 3 records each photo’s licence and author in `dataset/sources.csv`. The raters used three reference photos hosted on Commons.

| Photo | Licence |
|---|---|
| [Haku patasi.jpg][commons-haku] | CC BY-SA 3.0 |
| [Haku Patasi 01][commons-haku-01] | CC BY-SA 4.0 |
| [Haku Patasi 02][commons-haku-02] | CC BY-SA 4.0 |

## Limits

Round 1 covered three dresses and one seed per prompt. People who know these dresses still need to review the klein pictures. A Nepali reviewer found clothing errors in the v2 gallery. The gallery portraits have no recorded AI scores. The AI-rated v1 and v2 pairs used different images. The v1 and v2 training data also had gaps. Four of ten categories had no photos, and four more had 31 or fewer.

On a GPU, the default engine uses Apache 2.0 models for drawing and translation, plus the SD 1.5 safety checker. Without a GPU, the NLLB translator is for non-commercial use only. The SD 1.5 adapters use CreativeML Open RAIL-M. The rights to many of their training photos remain unclear. This summary is not legal advice.

[site]: https://dress.prashansa.com.np
[talk]: https://dress.prashansa.com.np/talk/
[lab]: https://dress.prashansa.com.np/lab/
[paper]: https://dress.prashansa.com.np/paper/
[about]: https://dress.prashansa.com.np/about/
[colab]: https://colab.research.google.com/github/Prasha0x0/nepali-dress-lora/blob/main/nepali_dress_lora.ipynb
[dataset]: https://huggingface.co/datasets/HFprasha/nepali-traditional-dress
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
