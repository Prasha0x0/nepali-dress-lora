// Subsets the web fonts. The Devanagari subset holds every Devanagari letter that the source files use,
// with all of its conjunct forms (HarfBuzz keeps the layout closure).
import { mkdir, readFile, readdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import subsetFont from 'subset-font';

const root = fileURLToPath(new URL('../', import.meta.url));
const out = join(root, 'src/assets/fonts');
const pkg = (p) => join(root, 'node_modules', p);

async function text(dir) {
  let all = '';
  for (const e of await readdir(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isDirectory()) all += await text(p);
    else if (/\.(astro|ts|json|md)$/.test(e.name)) all += await readFile(p, 'utf8');
  }
  return all;
}

const used = new Set([...(await text(join(root, 'src')))].filter((c) => c >= '\u0900' && c <= '\u097f'));
for (const c of '।॥०१२३४५६७८९\u200c\u200d\u25cc ') used.add(c);
let latin = '';
for (let c = 0x20; c < 0x7f; c++) latin += String.fromCharCode(c);
latin += ' ©×·éèāīūṭḍṇśṣñ‘’“”…•→←↑↓↗−±≤≥½σαε°';

const jobs = [
  ['newsreader.woff2', '@fontsource-variable/newsreader/files/newsreader-latin-opsz-normal.woff2', latin],
  ['newsreader-italic.woff2', '@fontsource-variable/newsreader/files/newsreader-latin-opsz-italic.woff2', latin],
  ['manrope.woff2', '@fontsource-variable/manrope/files/manrope-latin-wght-normal.woff2', latin],
  ['tiro-devanagari.woff2', '@fontsource/tiro-devanagari-hindi/files/tiro-devanagari-hindi-devanagari-400-normal.woff2', [...used].join('')],
];
await mkdir(out, { recursive: true });
for (const [name, from, chars] of jobs) {
  const buf = await subsetFont(await readFile(pkg(from)), chars, { targetFormat: 'woff2' });
  await writeFile(join(out, name), buf);
  console.log(`fonts: ${name} ${(buf.length / 1024).toFixed(1)} KB`);
}
