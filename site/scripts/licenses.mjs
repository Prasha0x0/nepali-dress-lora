// Writes dist/licenses.txt: the copyright notices and full licence texts of the fonts and libraries that the built pages carry.
// use: npm run build (it runs this script)
import { readFile, writeFile } from 'node:fs/promises';

const parts = [
  ['Newsreader (font, subset)', '@fontsource-variable/newsreader'],
  ['Manrope (font, subset)', '@fontsource-variable/manrope'],
  ['Tiro Devanagari Hindi (font, subset)', '@fontsource/tiro-devanagari-hindi'],
  ['three.js, with its GLTF loader and the meshopt decoder', 'three'],
];
let out = '';
for (const [name, pkg] of parts) {
  const { version } = JSON.parse(await readFile(`node_modules/${pkg}/package.json`, 'utf8'));
  const licence = (await readFile(`node_modules/${pkg}/LICENSE`, 'utf8')).trim();
  if (!/copyright/i.test(licence)) throw new Error(`${pkg}: the licence file has no copyright notice`);
  out += `${name}\n${pkg} ${version}\n${'='.repeat(72)}\n\n${licence}\n\n\n`;
}
const decoder = await readFile('node_modules/three/examples/jsm/libs/meshopt_decoder.module.js', 'utf8');
const notice = /^\s*(?:\/\/[^\n]*\n)+/.exec(decoder)?.[0].replace(/^\/\/ ?/gm, '').trim();
if (!notice) throw new Error('The meshopt decoder has no notice');
out += `meshopt decoder\n${'='.repeat(72)}\n\n${notice}\n`;
await writeFile('dist/licenses.txt', out);
console.log(`dist/licenses.txt: ${parts.length + 1} notices`);
