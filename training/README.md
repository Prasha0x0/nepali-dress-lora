# Training and evaluation

This folder contains the scripts for training dress adapters and comparing the images they produce. The training photos are outside this repository. To train an adapter or compare faces against training photos, you need your own photo set in the same format. A [public photo collection](https://huggingface.co/datasets/HFprasha/nepali-traditional-dress) is available.

## 1. Prepare the data

- `fetch.py` downloads the pinned model versions.
- `v3_manifest.py` builds the v3 photo list.
- `merge_sets.py` combines photo lists.
- `weight_rows.py` assigns weights to entries in the list.
- `shares.py` works out each group’s share of the weighted list.
- `check_clean.py` stops if the training list contains a test photo.
- `faces.py` finds face boxes in the training photos.

## 2. Train an adapter

- `klein_common.py` contains shared Klein helpers.
- `klein_prep.py` caches text embeddings and image latents before training.
- `klein_train.py` trains a LoRA on FLUX.2 klein 4B Base on one 16 GB GPU. It uses fp16 and gradient checkpointing, resumes from the newest checkpoint, and gives faces zero weight in the loss.
- `sd15_train.py` trains the SD 1.5 v3 adapter starting from the v2 LoRA.

## 3. Generate images

- `dress_text.py` and `details.json` hold the fixed dress descriptions.
- `to_english.py` translates prompts into English.
- `qwen_translate.py` translates prompts with Qwen.
- `eval_prompts.json` holds 72 test prompts and 24 development prompts.
- `show_prompts.json` holds the site prompts.
- `make_jobs.py` lists generation jobs. Each setup gets the same seed for a given prompt.
- `klein_gen.py` generates FLUX.2 klein 4B images with or without a LoRA.
- `app_gen.py` reproduces SD 1.5 app generation in Fast mode.
- `klein_app_check.py` checks whether the Klein app fits on a T4.
- `seq.py` saves denoising steps for the site.

To reproduce dress test rounds 1 and 2 with `to_english.py`, `qwen_translate.py` and `app_gen.py`, use `nepali_dress_lora.py` from commit `02732d5` because the current app uses a new translator.

## 4. Review the images

- `face_gate.py` compares generated faces with training faces.
- `blind.py` hides setup names, merges ratings and compares setups.
- `montage.py` makes picture sheets.
- `contact.py` makes contact sheets.
- `refs_sheet.py` makes reference sheets.
- `typical.py` makes sheets of ranked examples.
- `rate_page.py` builds a human rating page from `rate_template.html`.
- `rater_brief.md` gives raters their instructions.
- `extra_stats.py` reports additional paired comparisons.

## 5. The prompt translator

- `make_translator.py` rebuilds the Nepali Prompt Translator from Gemma 4 E4B without fine-tuning. It keeps the text model, cuts the vocabulary from 262,144 to 109,073 word pieces and stores the linear layer weights in 4 bits. `token_ids.json` matches each row in the smaller vocabulary to its original token number.
- `translator_prompt.json` is the source of the released `prompt.json`. It holds the rules, two examples and a word list with 2,463 entries. When a request needs translation, the app sends the matching entries along with the rules and examples. The translator first rewrites the request in Devanagari, then translates it into English.

See the [evaluation plan](../results/v3/EVAL_PLAN.md), the [dress test results for rounds 1 and 2](../results/v3/README.md) and the [prompt translator test](../results/translator/README.md).
