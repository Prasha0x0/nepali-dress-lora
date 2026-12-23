import { mkdir, readFile, realpath, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { parse } from 'parse5';
import { attribute, elements, filesBelow, readHtml } from './build-headers.mjs';
import { resolveRoute } from './serve.mjs';

const { values } = parseArgs({ options: { 'external-list': { type: 'boolean' } } });
const root = await realpath('dist');
const site = new URL('https://dress.prashansa.com.np');
const external = new Set();
const problems = new Set();
const anchors = new Map();
const references = [];
const routes = new Map();

// In srcset a URL token can contain commas, including a data URL's first comma.
function* candidates(value) {
  let i = 0;
  while (i < value.length) {
    while (i < value.length && /[\t\n\f\r ,]/.test(value[i])) i++;
    const start = i;
    while (i < value.length && !/[\t\n\f\r ]/.test(value[i])) i++;
    const token = value.slice(start, i);
    if (!token) break;
    yield token.replace(/,+$/, '');
    if (token.endsWith(',')) continue;
    let parentheses = 0;
    while (i < value.length) {
      const char = value[i++];
      if (char === '(') parentheses++;
      if (char === ')' && parentheses) parentheses--;
      if (char === ',' && parentheses === 0) break;
    }
  }
}

function ids(nodes) {
  const names = new Set();
  for (const node of nodes) {
    const id = attribute(node, 'id');
    if (id) names.add(id);
    if (node.tagName === 'a' && attribute(node, 'name')) names.add(attribute(node, 'name'));
  }
  return names;
}

for await (const filename of filesBelow(root)) {
  if (!/\.html$/i.test(filename)) continue;
  const relative = path.relative(root, filename).split(path.sep).map(encodeURIComponent).join('/');
  const page = new URL(`/${relative.replace(/(^|\/)index\.html$/, '$1')}`, site);
  const nodes = [...elements(await readHtml(filename, { scriptingEnabled: false }))];
  anchors.set(filename, ids(nodes));
  const baseNode = nodes.find(node => node.tagName === 'base' && attribute(node, 'href') !== undefined);
  const base = baseNode ? new URL(attribute(baseNode, 'href'), page) : page;
  for (const node of nodes) {
    for (const { name, value } of node.attrs) {
      if (!['href', 'src', 'poster', 'srcset', 'imagesrcset', 'srcset', 'action', 'formaction', 'cite'].includes(name) &&
          !(node.tagName === 'object' && name === 'data')) continue;
      for (const reference of ['srcset', 'imagesrcset'].includes(name) ? candidates(value) : [value]) {
        references.push({ page, base: node === baseNode ? page : base, reference });
      }
    }
  }
}

for (const { page, base, reference } of references) {
  try {
    const url = new URL(reference, base);
    if (url.protocol === 'data:' || url.protocol === 'blob:') continue;
    if (url.protocol === 'javascript:') throw new Error('script URL');
    if (url.origin !== site.origin) {
      external.add(url.href);
      continue;
    }
    if (!routes.has(url.pathname)) routes.set(url.pathname, await resolveRoute(root, url.pathname));
    const route = routes.get(url.pathname);
    if (!route) throw new Error('missing file');
    const fragment = decodeURIComponent(url.hash.slice(1).split(':~:')[0]);
    if (!fragment) continue;
    if (/\.svg$/i.test(route.filename) && !anchors.has(route.filename)) {
      anchors.set(route.filename, ids(elements(parse(await readFile(route.filename, 'utf8')))));
    }
    const names = anchors.get(route.filename);
    if (names && !names.has(fragment) &&
        !(/\.html$/i.test(route.filename) && fragment.toLowerCase() === 'top')) {
      throw new Error(`missing fragment #${fragment}`);
    }
  } catch (error) {
    problems.add(`${page.pathname} -> ${reference} (${error.message})`);
  }
}
const sorted = [...external].sort();
for (const link of sorted) console.log(`External ${link}`);
if (!anchors.size) throw new Error('No HTML in dist');
if (problems.size) throw new Error([...problems].sort().join('\n'));
if (values['external-list']) {
  const urls = sorted.filter(link => /^https?:\/\//.test(link));
  if (!urls.length) throw new Error('No external HTTP links found');
  await mkdir('reports', { recursive: true });
  await writeFile('reports/external-urls.txt', urls.join('\n') + '\n', 'utf8');
}
console.log(`Checked ${references.length} references`);
