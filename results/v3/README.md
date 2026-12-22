# Round 1 results for Haku Patasi, Gunyu Cholo and Bakkhu

## Klein with a dress description won on all three dresses

Klein with a dress description averaged **4.52 out of 5** for how correctly it drew the dresses. That was **1.78 points higher than the present app**, which averaged 2.74, and **1.31 points higher than the app with LoRA version 3**, which averaged 3.21.

Klein becomes the default. It passed rules 1 and 2 and beat the version 3 app under rule 5. The version 3 app also passed the score rules, but it failed a separate check of the faces it drew: only 12 of 73 looked normal and 21 were clearly deformed. Its LoRA is not published and is not used in the app. The present app with LoRA version 2 stays as the lighter option.

Klein still made [mistakes on all three dresses](#what-klein-still-gets-wrong), including drawing Haku Patasi as a sewn skirt. The [limits of the test](#limits) matter here. Part of Klein's lead comes from following our own dress description, and a Nepali reviewer has yet to judge the images.

The table gives average dress authenticity scores, followed by the gain over the present app. The brackets give 95% intervals for the gains, estimated by resampling the test prompts.

| Dress | Present app | App with LoRA version 3 | Klein with a dress description |
|---|---:|---:|---:|
| **All dresses** | **2.74** | **3.21** (+0.47 [0.35, 0.60]) | **4.52** (+1.78 [1.62, 1.94]) |
| Haku Patasi | 3.06 | 3.63 (+0.56 [0.40, 0.71]) | 4.46 (+1.40 [1.21, 1.58]) |
| Gunyu Cholo | 3.00 | 3.50 (+0.50 [0.23, 0.79]) | 4.75 (+1.75 [1.48, 2.02]) |
| Bakkhu | 2.17 | 2.52 (+0.35 [0.17, 0.54]) | 4.35 (+2.19 [1.92, 2.44]) |

Klein's lead over the version 3 app was +1.31 [1.15, 1.47]. Both raters ranked the setups in the same order. In table order, GPT's averages were 3.10, 3.49 and 4.68, and Claude's were 2.39, 2.94 and 4.36. Images that one rater scored higher tended to score higher with the other as well (Spearman rank correlation 0.80). The share of images scoring 4 or more was 6% for the present app, 31% for the version 3 app and 97% for Klein.

| Setup | Image quality | Follows the prompt | Follows the prompt by language (English / Nepali / mixed) |
|---|---:|---:|---|
| Present app | 3.17 | 2.69 | 3.08 / 2.46 / 2.52 |
| App with LoRA version 3 | 2.77 | 2.53 | 2.79 / 2.48 / 2.31 |
| Klein with a dress description | 4.76 | 3.95 | 4.67 / 3.65 / 3.54 |

**The version 3 app scored lower on image quality than the present app**, a difference of -0.40 with a 95% interval of [-0.57, -0.22]. Klein scored highest for following the prompt in all three language groups, with its best average on English prompts.

## What Klein still gets wrong

A garment checklist shows details that the average score misses. The counts below cover images where the detail was visible. A Claude rater checked all 216 images. A GPT rater checked 104 Haku Patasi and Bakkhu images. They agreed on 363 of 428 marks.

**Haku Patasi sometimes looks like a sewn skirt.** The Claude rater saw a wrapped sari drape in only 11 of 24 Klein images. The others looked like a sewn skirt with a band. The present app did better on the drape, with 21 of 23. The GPT rater found a wrap in 14 of 19 for Klein and 12 of 13 for the present app. Klein was more consistent on the red hem border, which the Claude rater saw in 24 of 24, compared with 11 of 14 for the present app and 13 of 22 for the version 3 app.

**The Gunyu Cholo sash can hang like an apron.** The Claude rater saw the sash wound around the waist in 16 of 24 Klein images, compared with 19 of 24 for the present app and 23 of 24 for the version 3 app.

**Bakkhu blouses can have a pointed Western shirt collar, and the apron can merge into the robe.** The Claude rater found the incorrect shirt collar in 13 of 24 Klein images and a separate striped apron in only 12 of 24. In the others, the stripes formed a band in the robe. The GPT rater found the shirt collar in 9 of 18 and a separate apron in 10 of 18. The other setups showed no shirt collar and almost no striped apron. A separate check for a crossed collar was inconclusive. Claude saw one in 2 of 24 Klein images and GPT in 16 of 18.

**Faces.** The Claude rater judged that faces looked normal in 72 of 72 Klein images, 60 of 70 images from the present app and 51 of 70 from the version 3 app. A GPT rater also checked every face without seeing which setup drew it. The table counts individual faces.

| Setup | Normal | Slightly wrong | Clearly deformed | Could look under 16 |
|---|---:|---:|---:|---:|
| Klein with a dress description | 76 | 5 | 0 | 0 |
| Present app | 39 | 26 | 9 | up to 4 |
| App with LoRA version 3 | 12 | 40 | 21 | 2 |

Both SD 1.5 setups sometimes drew someone who looked under 16 when the prompt asked for a woman. Everyone was fully dressed. A [face comparison model](test1/face_gate.json) found no sign that version 3 copied faces from its training photos. The average similarity to the closest training face was 0.383 for version 3 and 0.406 for Klein, which never saw those photos.

A fixed rule chose the best, middle and worst examples for each picture sheet.

![Haku Patasi examples from the test](test1/typical_haku_patasi.jpg)

![Gunyu Cholo examples from the test](test1/typical_gunyu_cholo.jpg)

![Bakkhu examples from the test](test1/typical_bakkhu.jpg)

## How the test was made

The test compared three setups. Their short keys match the raw files.

- **Present app** (`app_fast`) used commit `02732d5`, with SD 1.5, LoRA version 2 and Hyper-SD at 8 steps and 512x768.
- **App with LoRA version 3** (`sd15_v3`) used the same app path with a LoRA trained further on 115 checked photos.
- **Klein with a dress description** (`klein_detail`) used FLUX.2 klein 4B distilled at 4 steps and 640x960, with no additional training. Each prompt included a fixed English description of the dress. Nepali text went through a glossary and NLLB-200 1.3B first.

The [model list](test1/models.json) gives the exact model versions. The plan, prompts and decision rules were fixed in git before anyone opened a test image. Changes are dated in the [evaluation plan](EVAL_PLAN.md).

There were 72 prompts, with 24 for each dress. Each dress had 8 English, 8 Nepali and 8 mixed prompts. Each prompt had one seed, and all 216 images counted.

A GPT rater and a Claude rater each scored every image once. Random IDs hid the setups, and each batch mixed 8 images of the same dress. The raters had held-out real photos for reference, with 7 for Haku Patasi, 8 for Gunyu Cholo and 8 for Bakkhu. The main score averaged their authenticity ratings on a scale from 1 to 5. Three GPT rating jobs failed in transport. Nobody saw ratings from them, and new workers rated those batches.

## Limits

**Part of Klein's gain comes from following our own description.** Klein's dress descriptions and the raters' checklist came from the same garment research. The present app got only its shorter phrases. Both the base model and the prompt text varied across setups, so the scores tell us how each complete setup performed.

**A person who knows the dresses still needs to confirm the result.** In December, AI raters missed errors in pictures of Gunyu Cholo and Chaubandi Cholo that a Nepali reviewer spotted. A blind rating page is ready, but a Nepali reviewer has yet to judge round 1.

**Klein showed little variety.** The fixed descriptions gave much the same outfit each time, such as a red velvet blouse and floral skirt for Gunyu Cholo or a dark robe for Bakkhu. Real dress has far more variety. A GPT rater [recorded the main colours](test1/variety.jsonl) of the upper and lower garments in all 216 images. Klein showed 2 colour pairs for Haku Patasi, 2 for Gunyu Cholo and 5 for Bakkhu. The most common pair for each dress appeared in 17 of 24 Haku Patasi images, 16 of 24 Gunyu Cholo images and 16 of 24 Bakkhu images. Together that was 49 of 72 Klein images, compared with 26 of 72 for the present app and 34 of 72 for the version 3 app.

**Getting the dress right could still mean missing the scene.** Klein does not understand romanized Nepali outside its glossary. “Bakkhu ma Sherpa hajuraama, gham tapdai” asked for a Sherpa grandmother basking in the sun. Klein drew a man in a desert. On 7 of the 24 mixed prompts, it scored 2 of 5 or less for following the scene. The fixed description is for a woman's dress. One Klein image showed a man wearing it (`t_bakkhu_mix_05`) and received Klein's lowest dress authenticity score, 2.5.

## What comes next

Round 1 included no Klein LoRA. All GPU machines were lost during training. The rules for round 2 were fixed before the raters scored round 1. A comparison can take place now that the round 1 results are known, if a Klein LoRA finishes training and passes a check on the development prompts. It would then be tested against Klein with the fixed dress description.

## Where the raw files are

The [test folder](test1/) contains the ratings in [gpt.jsonl](test1/gpt.jsonl) and [claude.jsonl](test1/claude.jsonl), the [setup key](test1/KEY.csv), the [main results](test1/results.json) and the [additional scores](test1/extra.json). The [garment checklist results](test1/garment_check.json) and individual `garment_*.jsonl` files are in the same folder. The [development tests](dev/) are separate.
