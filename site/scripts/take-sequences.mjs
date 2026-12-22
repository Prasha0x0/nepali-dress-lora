// Takes saved denoising sequences (sequences.json and its frames) into the site.
// use: node scripts/take-sequences.mjs [--add] [--only=id,id] <folder> [<folder> ...]
//   --add keeps the present sequences and puts the new ones behind them. --only takes these ids.
// The frames are only compressed again. Nothing is painted or blended.
// A run with more than 8 steps shows every second step, and its id gets the number of steps (s_haku_02_28).
// The old pictures go only when every new one is ready.
import { cp, mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import sharp from 'sharp';

const args = process.argv.slice(2), out = 'src/assets/sequences', data = 'src/data/sequences.json', fresh = `${out}.new`;
const folders = args.filter((arg) => !arg.startsWith('--'));
const only = args.find((arg) => arg.startsWith('--only='))?.slice(7).split(',');
if (!folders.length) {
  console.error('use: node scripts/take-sequences.mjs [--add] [--only=id,id] <folder> [<folder> ...]');
  process.exit(2);
}
await rm(fresh, { recursive: true, force: true });
const runs = [];
if (args.includes('--add')) {
  runs.push(...JSON.parse(await readFile(data, 'utf8')));
  await cp(out, fresh, { recursive: true });
}
const before = runs.length;
let bytes = 0;
for (const folder of folders) {
  const { model, sequences } = JSON.parse(await readFile(join(folder, 'sequences.json'), 'utf8'));
  for (const s of sequences.filter(({ id }) => !only || only.includes(id))) {
    if (!s.prompt_used.startsWith(s.prompt_en)) throw new Error(`${s.id}: the full prompt does not start with the English prompt`);
    const long = s.steps > 8, id = long ? `${s.id}_${s.steps}` : s.id;
    if (runs.some((run) => run.id === id)) throw new Error(`${id} is there already`);
    const steps = [];
    for (const file of s.frames) {
      const step = Number(/step_(\d+)\./.exec(file)[1]);
      if (long && step % 2) continue;
      const last = step === s.steps;
      const image = await sharp(join(folder, file)).webp({ quality: last ? 82 : 58, effort: 6 }).toBuffer();
      const target = join(fresh, id, `${step}.webp`);
      await mkdir(dirname(target), { recursive: true });
      await writeFile(target, image);
      bytes += image.length;
      steps.push(step);
    }
    if (steps.at(-1) !== s.steps) throw new Error(`${id}: the last step is missing`);
    runs.push({
      id, dress: s.dress.replace('_', '-'), prompt_en: s.prompt_en, prompt_ne: s.prompt_ne,
      description: s.prompt_used.slice(s.prompt_en.length).trim(),
      model, seed: s.seed, total: s.steps, guidance: s.guidance, width: s.width, height: s.height, steps,
    });
  }
}
if (runs.length === before) throw new Error('No sequence found. The old pictures stay.');
await rm(out, { recursive: true, force: true });
await rename(fresh, out);
await writeFile(data, `${JSON.stringify(runs, null, 1)}\n`);
console.log(`${runs.length - before} new sequences, ${(bytes / 1e6).toFixed(1)} MB, ${runs.length} in total`);
