# Nepali dress site

This folder holds version 2 of <https://dress.prashansa.com.np>. It uses Astro 7 and three.js to build a static site with no server code.

| Page | What you can do |
| --- | --- |
| `/` | Watch the opening film, then scroll through 3D models of Haku Patasi, Gunyu Cholo, and Bakkhu. Follow saved steps as a diffusion model turns noise into a portrait. |
| `/talk/` | Present 16 slides with keyboard or touch controls. Open the overview or speaker notes, use full screen, or download the PDF. |
| `/paper/` | Read the study and its test results on the web or as a PDF. |
| `/lab/` | Identify dress details, score test pictures, and explore all 72 prompts by dress and language. Add noise to a photo, try a low-rank weave, or look up Nepali words. A photo you select stays in your browser. |
| `/about/` | Find the project credits, licenses, citation instructions, and a link to GitHub Issues. |

## Build and preview

Use Node 26. Run all commands from `site/`. Install the dependencies and Chromium first.

```sh
npm ci
npx playwright install chromium
```

On a minimal Linux system, use `npx playwright install --with-deps chromium`. Run `npm run dev` for a local preview while editing. Run `npm run build` to write the site to `dist/`. The build prepares fonts, writes licenses and HTTP headers, and uses Chromium to print the paper and talk PDFs. Run `npm run preview` to serve the build with Wrangler.

## Opening film and scroll journey

The film and the scroll journey share one WebGL canvas, one renderer, and one `World`. Only one draws at a time. `src/scene/film-timeline.ts` holds the film script. Its `filmAt` function is a pure function of time and screen orientation. It chooses the shot, camera view, and text for each frame. Without a usable GPU, `film-lite.ts` draws the film on the CPU. The journey then shows posters and lists of dress parts.

The film plays by default, even when the system requests reduced motion. If a visitor pauses the film, it stays paused after a reload. With Save-Data on, the poster stays up until the visitor presses Play. The journey follows the system's reduced motion setting until the visitor chooses a setting in the header. That choice survives a reload. The header can pause both the film and the journey.

| Review address | What it shows |
| --- | --- |
| `/?film=12.5` | Holds the film at 12.5 seconds. |
| `/?film=lite` | Uses the CPU renderer for the film. |
| `/?tier=low`, `/?tier=mid`, `/?tier=high` | Selects the 3D quality tier. |
| `/?gl=off` | Opens the page without WebGL. |
| `/?gl=software` | Allows software WebGL for review. |

## Results and lab data

To import a set of test results, run the following command with your files and chosen setup.

```sh
node scripts/take-final.mjs <results.json> <eval_prompts.json> <chosen setup>
```

The importer reapplies the evaluation plan and writes `src/data/final.json`. It writes nothing if the numbers are incomplete or the rules choose another setup.

Run `node scripts/build-lab.mjs` after changing the lab inputs. It reads the test ratings from `results/v3/test1/` and the prompts and word list from `training/` at the repository root. It checks the mean scores for each setup, both overall and by dress, against the published `results/v3/test1/results.json`. It also checks the scores for the example pictures. Fix any mismatch before updating the data. The script writes `prompts.json`, `judge.json`, and `words.json` to `src/data/lab/` only after the checks pass. Commit the generated JSON.

## Tests and audits

- `npm test` checks the results importer, lab data, film timeline, and header builder.
- `npm run verify` checks types, builds the site, and checks internal links and references.
- After a build, run `node scripts/check-world.mjs` to test the film and journey in a browser with software graphics. It blocks or delays files and simulates loss of the WebGL context. Allow about ten minutes. Add `film` to run just the film cases.

Run `node scripts/audit.mjs` after a build for the full audit. Use `--only` to select `axe`, `layout`, `scripts`, or `lighthouse`. Use `--route` to select a page and `--preset` to select `desktop` or `mobile`.

```sh
node scripts/audit.mjs --only=axe --route=/lab/ --preset=mobile
node scripts/audit.mjs --only=lighthouse --route=/paper/ --preset=desktop
```

The axe checks cover both themes. Layout checks cover widths from 320 to 1440 pixels. Script checks cover page controls, keyboard focus, and content with JavaScript disabled. Reports go to `reports/`. Run one Lighthouse job at a time per machine. Each job runs three passes and checks the median for each score.

## Screenshots and posters

`node scripts/shoot.mjs` captures full pages and contact sheets from the build. It saves them in `reports/shoot/`. To capture six scroll positions on the home page, run this command.

```sh
node scripts/shoot.mjs --route=/ --preset=mobile --theme=dark --steps=6
```

After a scene change, build once to give the poster scripts a page to capture. Run both scripts, then build again to include the new pictures.

```sh
npm run build
npm run posters
npm run film-poster
npm run build
```

`posters` writes wide and tall journey stills to `src/assets/posters/` and the link preview to `public/og.jpg`. `film-poster` refreshes the opening film poster. Commit the updated pictures.

## CI and deployment

The **Site** workflow runs `npm test` and `npm run verify`. It uploads `dist/` as `site-dist` and keeps the artifact for seven days. The audit matrix uses that build for all five pages and `/404`, each on desktop and mobile. Every combination runs axe, layout, and script checks. Select **lighthouse** under **Run workflow** to add Lighthouse for the five indexable pages on both devices. CI also checks external links on runs other than pull requests.

To deploy the audited build, download `site-dist` from the successful workflow run for your commit. Extract its contents, including hidden files, directly into `site/dist/`. For your own copy, first change the project address in `wrangler.jsonc`. From `site/`, publish the extracted files as static assets on Cloudflare Workers.

```sh
npx wrangler deploy
```

## Pictures, models, and licenses

The 3D models are in `src/assets/models/`. The Blender scripts that make them are in `tools/models/` alongside their README. The figure uses a CC0 mesh from Blender Studio Human Base Meshes 1.4.1. The painted landscapes and portraits come from image models. The saved steps come from runs of FLUX.2 klein 4B.

The repository's MIT license covers the code. Newsreader, Manrope, and Tiro Devanagari Hindi use the SIL Open Font License 1.1. Three.js uses the MIT license. The build writes the font and three.js notices to `dist/licenses.txt`.
