import { readdir, readFile, rename, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { parse } from 'parse5';

export async function* filesBelow(dir) {
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const filename = path.join(dir, entry.name);
    if (entry.isDirectory()) yield* filesBelow(filename);
    else if (entry.isFile()) yield filename;
  }
}

export function* elements(node) {
  if (node.tagName) yield node;
  for (const child of node.childNodes ?? []) yield* elements(child);
  if (node.content) yield* elements(node.content);
}

export async function readHtml(filename, options = {}) {
  return parse(await readFile(filename, 'utf8'), options);
}

export function attribute(node, name) {
  return node.attrs.find(attr => attr.name === name)?.value;
}

const headers = `/*
  Content-Security-Policy: default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src 'self' blob: data:; font-src 'self'; connect-src 'self' blob:; manifest-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; object-src 'none'; upgrade-insecure-requests
  Strict-Transport-Security: max-age=31536000; includeSubDomains
  X-Content-Type-Options: nosniff
  Referrer-Policy: strict-origin-when-cross-origin
  Permissions-Policy: camera=(), microphone=(), geolocation=(), payment=(), usb=()
  X-Frame-Options: DENY
  Cache-Control: public, max-age=0, must-revalidate

/_astro/*
  ! Cache-Control
  Cache-Control: public, max-age=31536000, immutable
`;

async function build() {
  const failures = new Set();
  let pages = 0;
  function inspect(source, filename, scriptingEnabled, depth = 0) {
    const doc = parse(source, { sourceCodeLocationInfo: true, scriptingEnabled });
    for (const node of elements(doc)) {
      const location = `${filename}:${node.sourceCodeLocation?.startLine ?? 1}`;
      const fail = reason => failures.add(`${location} <${node.tagName}> ${reason}`);
      if (node.tagName === 'style') fail('inline stylesheet');
      for (const attr of node.attrs) {
        if (/^on/i.test(attr.name) || attr.name === 'style') fail(attr.name);
        if (attr.name === 'srcdoc') {
          if (depth >= 12) fail('srcdoc nesting exceeds inspection limit');
          else inspect(attr.value, `${location}[srcdoc]`, scriptingEnabled, depth + 1);
        }
      }
      if (node.tagName !== 'script') continue;
      const src = attribute(node, 'src')?.trim();
      const json = attribute(node, 'type')?.trim().toLowerCase() === 'application/ld+json';
      const body = (node.childNodes ?? []).map(child => child.value ?? '').join('').trim();
      if (!src && !json) fail('inline script');
      if (src && body) fail('script body with src');
      if (json && !src) {
        try {
          JSON.parse(body);
        } catch {
          fail('invalid JSON-LD');
        }
      }
    }
  }
  for await (const filename of filesBelow('dist')) {
    if (!/\.html$/i.test(filename)) continue;
    pages++;
    const source = await readFile(filename, 'utf8');
    inspect(source, filename, true);
    inspect(source, filename, false);
  }
  if (!pages) throw new Error('No HTML in dist');
  if (failures.size) throw new Error([...failures].join('\n'));
  const temp = `dist/_headers.${process.pid}.tmp`;
  await writeFile(temp, headers, 'utf8');
  await rename(temp, 'dist/_headers');
  console.log(`Checked ${pages} HTML files and wrote dist/_headers`);
}

if (import.meta.main) await build();
