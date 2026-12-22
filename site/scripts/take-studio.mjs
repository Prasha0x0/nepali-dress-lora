// Takes the studio pictures of the 3D models into the site: the whole figure, and one close-up for each part.
// use: node scripts/take-studio.mjs <folder with <id>_poster.jpg and <id>_detail_<part>.jpg>
import { mkdir, readdir, rm } from 'node:fs/promises';
import { join } from 'node:path';
import sharp from 'sharp';

const folder = process.argv[2], out = 'src/assets/studio';
await rm(out, { recursive: true, force: true });
let bytes = 0;
for (const file of (await readdir(folder)).filter((f) => f.endsWith('.jpg'))) {
  const [, id, part] = /^([a-z-]+)_(?:poster|detail_(\w+))\.jpg$/.exec(file) ?? [];
  if (!id) continue;
  const target = join(out, id, `${part ?? 'whole'}.webp`);
  await mkdir(join(out, id), { recursive: true });
  bytes += (await sharp(join(folder, file)).resize(part ? 480 : 1100).webp({ quality: part ? 78 : 84, effort: 6 }).toFile(target)).size;
}
console.log(`${Math.round(bytes / 1024)} KB in ${out}`);
