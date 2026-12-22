# Translating picture prompts for the dress app

This test asked whether changing the translator helped klein draw what a Nepali speaker asked for. Across 96 requests, the average score for following the request rose from **2.24 to 3.22 out of 5**. The largest gain was for Nepali typed in Latin letters.

## How the test worked

An AI model wrote 48 new prompts for each of two rounds. Each round had 16 prompts apiece for Haku Patasi, Gunyu Cholo and Bakkhu. Of the 48 prompts, 18 used Devanagari, 18 used Nepali typed in Latin letters and 12 mixed Nepali and English.

The earlier app used a glossary and looked up romanized Nepali words one by one. For Devanagari, the klein setup tested here used NLLB-200 distilled 1.3B. The new translator rewrote each request in Devanagari before translating it into English. For each request, klein drew one picture from each translation. Both pictures used the same seed and the same dress description.

One AI judge rated how well each English text kept the meaning of the request. In a separate session it rated how well each picture followed the request. Both scores ran from 1 to 5. The judge saw the versions as A and B in random order, with the translator names hidden.

In round 1, the judge sometimes credited a translation for details it had left in Nepali. The judge could read Nepali, but the image model could not use those words. We repeated the round 1 text rating and asked the judge to give no credit for scene details left in Nepali. The tables use the corrected rating. The first rating averaged 3.35 for the earlier app and 3.81 for the new translator.

## Results across both rounds

| Mean score out of 5 | Earlier app | New translator | Gain (95% interval) |
|---|---:|---:|---|
| English text keeps the meaning, all 96 | 2.02 | 3.56 | +1.54 [1.27, 1.81] |
| Picture follows the request, all 96 | 2.24 | 3.22 | +0.98 [0.75, 1.22] |
| Picture, Devanagari (36) | 2.25 | 2.92 | +0.67 [0.42, 0.92] |
| Picture, Latin letters (36) | 1.72 | 3.19 | +1.47 [1.11, 1.83] |
| Picture, mixed (24) | 3.00 | 3.71 | +0.71 [0.21, 1.25] |

| English texts, out of 96 | Earlier app | New translator |
|---|---:|---:|
| Scored 4 or 5 | 11 | 46 |
| Scored 1 or 2 | 69 | 22 |
| Marked as absurd or offensive | 15 | 7 |

## Picture scores in each round

| Round | Prompts | Earlier app | New translator | Gain (95% interval) |
|---|---:|---:|---:|---|
| 1 | 48 | 2.10 | 3.23 | +1.12 [0.81, 1.46] |
| 2 | 48 | 2.38 | 3.21 | +0.83 [0.52, 1.15] |

## Two requests in the test

| Request | Earlier app | New translator |
|---|---|---|
| हाकु पटासी लाएकी हजुरआमा झ्यालबाट चियाउँदै | A grandmother with haku patasi is chewing through a window | A grandmother in haku patasi peeking from the window |
| gunyu cholo layera badal herdai meri hajurama | gunyu cholo layera badal looking meri grandmother | My grandmother in gunyu cholo looking at the clouds |

In the first request, the grandmother was peeking out of a window. Both translations kept the dress name, but the earlier one changed her action. In the second, the earlier app found “grandmother” while leaving the word for clouds untranslated.

## Mistakes and limits

Rare verbs such as winnowing still caused trouble. Shaking off snow became “kneading snow.” One request showed a shop owner lifting a shutter while holding a key between her teeth. The translation dropped the key and said “bitten by real teeth.” The translator can also change the scene when a short word written in Latin letters has two meanings or a prompt describes several actions. The app shows the English prompt so you can check the wording.

An AI model wrote the requests, one AI judge rated the results, and each request had one seed. A Nepali reader has yet to judge the translations or check the word list.

## Changes between and after the rounds

Between rounds, the word list grew from about 1,400 to 2,465 entries. The model file stayed the same.

After round 2, 23 family terms received shorter English names, such as “aunt.” Two terms for young people now translate as “young woman” and “young man.” Two entries were removed, leaving 2,463. This last version of the list has not been rated again.

## Reading the files

[test1.json](test1.json) and [test2.json](test2.json) contain the prompts, translations and ratings for their respective rounds. [summary.json](summary.json) contains the summary results.

| Field | Meaning |
|---|---|
| `id` | Identifier for the test request. |
| `dress` | Dress named for the request. |
| `lang` | `ne` for Devanagari, `rom` for Nepali typed in Latin letters, `mix` for mixed Nepali and English. |
| `prompt` | Original picture request. |
| `meaning_en` | Intended meaning of the request in English. |
| `nllb` | Translation from the earlier app. |
| `gemma` | Translation from the new translator. |
| `text_score` | Ratings for how well the English texts kept the meaning, from 1 to 5. |
| `picture_score` | Ratings for how well the pictures followed the request, from 1 to 5. |
| `grave_error` | Whether the judge marked a translation as absurd or offensive. |
| `text_score_first_rating` | Original round 1 text ratings, before the instruction about untranslated words. |
