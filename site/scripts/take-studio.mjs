// Takes the studio pictures of the 3D models into the site: the whole figure, and one close-up for each part.
// use: node scripts/take-studio.mjs <folder with <id>_poster.jpg and <id>_detail_<part>.jpg>
// The old pictures go only when every new one is ready.
import { mkdir, readdir, rename, rm } from 'node:fs/promises';
import { join } from 'node:path';
import sharp from 'sharp';

const folder = process.argv[2], out = 'src/assets/studio', fresh = `${out}.new`;
if (!folder) {
  console.error('use: node scripts/take-studio.mjs <folder>');
  process.exit(2);
}
const pictures = (await readdir(folder)).map((file) => [file, /^([a-z-]+)_(?:poster|detail_(\w+))\.jpg$/.exec(file)]).filter(([, m]) => m);
if (!pictures.length) throw new Error(`No studio pictures in ${folder}. The old pictures stay.`);
await rm(fresh, { recursive: true, force: true });
let bytes = 0;
for (const [file, [, id, part]] of pictures) {
  await mkdir(join(fresh, id), { recursive: true });
  const target = join(fresh, id, `${part ?? 'whole'}.webp`);
  bytes += (await sharp(join(folder, file)).resize(part ? 480 : 1100).webp({ quality: part ? 78 : 84, effort: 6 }).toFile(target)).size;
}
await rm(out, { recursive: true, force: true });
await rename(fresh, out);
console.log(`${Math.round(bytes / 1024)} KB in ${out}`);
