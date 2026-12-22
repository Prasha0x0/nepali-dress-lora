# Nepali dress site

## What it is

This folder holds the source for <https://dress.prashansa.com.np>. The site has 3D models of three Nepali dresses: Haku Patasi, Gunyu Cholo, and Bakkhu. It shows saved steps from a diffusion model as it turns noise into a picture. You can also view the test results and read the paper as a web page or a PDF. The site uses Astro 7 and three.js. It is static and has no server code.

## Build it

Use Node 26. Run all commands from the `site/` folder. First, install the dependencies and Chromium.

```sh
npm ci
npx playwright install chromium
```

The build uses Chromium to print the paper as a PDF. On a minimal Linux system, use `npx playwright install --with-deps chromium`.

Run `npm run dev` for a local preview. Run `npm run build` to write the site to `dist/`.

## Test it

`npm test` checks the script that imports test results. To import a set of results, run:

```sh
node scripts/take-final.mjs <results.json> <eval_prompts.json> <chosen setup>
```

The script reapplies the evaluation plan and writes `src/data/final.json`. It writes nothing if the numbers are incomplete or the rules choose another setup.

- `npm run verify` checks types, builds the site, and checks every internal link and reference.
- `node scripts/check-world.mjs` opens the built site in a browser with software graphics. It blocks or delays files to check that the page stays usable. This takes about five minutes.
- `node scripts/audit.mjs` runs accessibility checks and Lighthouse.

## Deploy it

For your own copy, first change the project address in `wrangler.jsonc`. After building the site, run `npx wrangler deploy` to publish `dist/` as static assets on Cloudflare Workers.

## Where the pictures and models come from

The 3D models are in `src/assets/models/`. The Blender scripts that make them are in `tools/models/`, alongside their README. The figure uses a CC0 mesh from Blender Studio Human Base Meshes 1.4.1. The painted landscapes and portraits come from image models. The saved steps come from runs of FLUX.2 klein 4B.

## Licenses

The repository’s MIT license covers the code. Newsreader, Manrope, and Tiro Devanagari Hindi use the SIL Open Font License 1.1. Three.js uses the MIT license. The build writes the font and three.js notices to `dist/licenses.txt`.
