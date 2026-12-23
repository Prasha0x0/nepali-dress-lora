// Smaller copies of the saved steps for the hanging cloths of the film. Each picture is only resized.
// The last step is the full picture from src/assets/sequences, so it needs no copy.
// use: node scripts/make-film-steps.mjs
import { mkdir, readFile, rm } from 'node:fs/promises';
import sharp from 'sharp';

const { runs, steps } = JSON.parse(await readFile('src/data/film-steps.json', 'utf8'));
const out = 'src/assets/film/steps';
await rm(out, { recursive: true, force: true });
await mkdir(out, { recursive: true });
for (const run of runs) for (const step of steps.slice(0, -1)) {
  const { size } = await sharp(`src/assets/sequences/${run}/${step}.webp`).resize(320, 480).webp({ quality: 58, effort: 6 }).toFile(`${out}/${run}-${step}.webp`);
  console.log(run, step, size);
}
