// Takes saved denoising sequences (sequences.json and its frames) into the site.
// use: node scripts/take-sequences.mjs <folder> [<folder> ...]
// The frames are only compressed again. Nothing is painted or blended.
// The old pictures go only when every new one is ready.
import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import sharp from 'sharp';

const folders = process.argv.slice(2), out = 'src/assets/sequences', fresh = `${out}.new`;
if (!folders.length) {
  console.error('use: node scripts/take-sequences.mjs <folder> [<folder> ...]');
  process.exit(2);
}
await rm(fresh, { recursive: true, force: true });
const runs = [];
let bytes = 0;
for (const folder of folders) {
  const { model, sequences } = JSON.parse(await readFile(join(folder, 'sequences.json'), 'utf8'));
  for (const s of sequences) {
    if (!s.prompt_used.startsWith(s.prompt_en)) throw new Error(`${s.id}: the full prompt does not start with the English prompt`);
    const steps = [];
    for (const file of s.frames) {
      const step = Number(/step_(\d+)\./.exec(file)[1]);
      const last = step === s.steps;
      const image = await sharp(join(folder, file)).webp({ quality: last ? 82 : 58, effort: 6 }).toBuffer();
      const target = join(fresh, s.id, `${step}.webp`);
      await mkdir(dirname(target), { recursive: true });
      await writeFile(target, image);
      bytes += image.length;
      steps.push(step);
    }
    runs.push({
      id: s.id, dress: s.dress.replace('_', '-'), prompt_en: s.prompt_en, prompt_ne: s.prompt_ne,
      description: s.prompt_used.slice(s.prompt_en.length).trim(),
      model, seed: s.seed, total: s.steps, guidance: s.guidance, width: s.width, height: s.height, steps,
    });
  }
}
if (!runs.length) throw new Error('No sequence found. The old pictures stay.');
await rm(out, { recursive: true, force: true });
await rename(fresh, out);
await writeFile('src/data/sequences.json', `${JSON.stringify(runs, null, 1)}\n`);
console.log(`${runs.length} sequences, ${(bytes / 1e6).toFixed(1)} MB`);
