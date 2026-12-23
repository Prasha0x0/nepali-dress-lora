import { readdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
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

export function renderHeaders() {
  return `/*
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
}

export function inspectHtml(source, filename = 'document') {
  const failures = new Set();
  function inspect(html, label, scriptingEnabled, depth) {
    const doc = parse(html, { sourceCodeLocationInfo: true, scriptingEnabled });
    for (const node of elements(doc)) {
      const location = `${label}:${node.sourceCodeLocation?.startLine ?? 1}`;
      const fail = reason => failures.add(`${location} <${node.tagName}> ${reason}`);
      if (node.tagName === 'style') fail('inline stylesheet');
      for (const attr of node.attrs) {
        if (/^on/i.test(attr.name) || attr.name === 'style') fail(`forbidden attribute ${attr.name}`);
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
  inspect(source, filename, true, 0);
  inspect(source, filename, false, 0);
  return [...failures];
}

export async function buildHeaders(dist = 'dist') {
  const failures = [];
  let pages = 0;
  for await (const filename of filesBelow(dist)) {
    if (!/\.html$/i.test(filename)) continue;
    pages++;
    failures.push(...inspectHtml(await readFile(filename, 'utf8'), filename));
  }
  if (!pages) throw new Error(`No HTML in ${dist}`);
  if (failures.length) throw new Error(failures.join('\n'));
  const output = path.join(dist, '_headers');
  const temp = `${output}.${process.pid}.tmp`;
  try {
    await writeFile(temp, renderHeaders(), 'utf8');
    await rename(temp, output);
  } finally {
    await rm(temp, { force: true });
  }
  return pages;
}

if (import.meta.main) console.log(`Checked ${await buildHeaders()} HTML files and wrote dist/_headers`);
