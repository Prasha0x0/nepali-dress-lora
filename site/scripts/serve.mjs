import { createReadStream } from 'node:fs';
import { readFile, realpath, stat } from 'node:fs/promises';
import { createServer } from 'node:http';
import path from 'node:path';
import { pipeline } from 'node:stream/promises';
import { createBrotliCompress, createGzip } from 'node:zlib';

const types = {
  html: 'text/html; charset=utf-8',
  js: 'text/javascript; charset=utf-8',
  mjs: 'text/javascript; charset=utf-8',
  css: 'text/css; charset=utf-8',
  svg: 'image/svg+xml',
  json: 'application/json',
  webp: 'image/webp',
  avif: 'image/avif',
  jpg: 'image/jpeg',
  jpeg: 'image/jpeg',
  png: 'image/png',
  ico: 'image/x-icon',
  woff2: 'font/woff2',
  glb: 'model/gltf-binary',
  bin: 'application/octet-stream',
  wasm: 'application/wasm',
  pdf: 'application/pdf',
  xml: 'application/xml',
  txt: 'text/plain; charset=utf-8',
  webmanifest: 'application/manifest+json',
};

function inside(root, filename) {
  const relative = path.relative(root, filename);
  return relative !== '..' && !relative.startsWith(`..${path.sep}`) && !path.isAbsolute(relative);
}

async function file(root, candidate) {
  try {
    const filename = await realpath(candidate);
    if (inside(root, filename) && (await stat(filename)).isFile()) return filename;
  } catch (error) {
    if (!['ENOENT', 'ENOTDIR'].includes(error.code)) throw error;
  }
  return null;
}

// The server and the link checker use the same static route lookup.
export async function resolveRoute(root, pathname) {
  const decoded = decodeURIComponent(pathname);
  if (!decoded.startsWith('/') || /[\0\\]/.test(decoded) || decoded.split('/').includes('..')) {
    throw new URIError('Invalid URL path');
  }
  if (decoded === '/_headers' || decoded === '/_redirects') return null;
  const candidate = path.resolve(root, `.${decoded}`);
  if (!inside(root, candidate)) return null;
  if (!decoded.endsWith('/')) {
    const exact = await file(root, candidate);
    if (exact) return { filename: exact };
  }
  const index = await file(root, path.join(candidate, 'index.html'));
  if (index) return { filename: index, directory: true };
  if (!decoded.endsWith('/') && !path.extname(decoded)) {
    const clean = await file(root, `${candidate}.html`);
    if (clean) return { filename: clean };
  }
  return null;
}

function parseHeaders(source) {
  const rules = [];
  let rule;
  for (const line of source.split(/\r?\n/)) {
    const value = line.trim();
    if (!value || value.startsWith('#')) continue;
    if (!/^\s/.test(line)) {
      if (!value.startsWith('/')) throw new Error(`Unsupported header path ${value}`);
      const pattern = value.split('*').map(part => part.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('.*');
      rule = { pattern: new RegExp(`^${pattern}$`), fields: [] };
      rules.push(rule);
    } else {
      const field = /^(?:!\s+([\w-]+)|([\w-]+):\s*(.*))$/.exec(value);
      if (!rule || !field) throw new Error(`Invalid _headers line ${line}`);
      rule.fields.push([field[1] ?? field[2], field[1] ? null : field[3]]);
    }
  }
  return rules;
}

function encoding(header = '') {
  const accepted = new Map();
  for (const entry of header.toLowerCase().split(',')) {
    const [name, weight] = entry.trim().split(/\s*;\s*q=/);
    accepted.set(name, weight === undefined ? 1 : Number(weight));
  }
  const quality = name => accepted.get(name) ?? accepted.get('*') ?? 0;
  const best = ['br', 'gzip'].sort((a, b) => quality(b) - quality(a))[0];
  return quality(best) > 0 ? best : null;
}

export async function serve(dir) {
  const root = await realpath(dir);
  const rules = parseHeaders(await readFile(path.join(root, '_headers'), 'utf8'));

  async function respond(req, res) {
    const url = new URL(req.url, 'http://127.0.0.1');
    for (const { pattern, fields } of rules) {
      if (!pattern.test(url.pathname)) continue;
      for (const [name, value] of fields) {
        if (value === null) res.removeHeader(name);
        else res.appendHeader(name, value);
      }
    }
    if (req.method !== 'HEAD' && req.method !== 'GET') {
      res.writeHead(405, { Allow: 'GET, HEAD' }).end();
      return;
    }
    const route = await resolveRoute(root, url.pathname);
    if (route?.directory && !url.pathname.endsWith('/')) {
      res.writeHead(308, { Location: `${url.pathname.replace(/^\/+/, '/')}/${url.search}` }).end();
      return;
    }
    const filename = route?.filename ?? await file(root, path.join(root, '404.html'));
    res.statusCode = route && url.pathname !== '/404' ? 200 : 404;
    if (!filename) {
      res.writeHead(404, { 'Content-Type': types.txt }).end('Page not found');
      return;
    }
    const mime = types[path.extname(filename).slice(1).toLowerCase()] ?? types.bin;
    res.setHeader('Content-Type', mime);
    const compressible = /^(text\/|image\/svg)|json|xml/.test(mime);
    const codec = compressible && encoding(req.headers['accept-encoding']);
    if (compressible) res.appendHeader('Vary', 'Accept-Encoding');
    if (codec) res.setHeader('Content-Encoding', codec);
    else res.setHeader('Content-Length', (await stat(filename)).size);
    if (req.method === 'HEAD') {
      res.end();
      return;
    }
    const source = createReadStream(filename);
    if (codec) {
      await pipeline(source, codec === 'br' ? createBrotliCompress() : createGzip(), res);
    } else {
      await pipeline(source, res);
    }
  }

  const server = createServer((req, res) => {
    respond(req, res).catch(error => {
      if (res.destroyed) return;
      if (res.headersSent) res.destroy();
      else res.writeHead(error instanceof URIError ? 400 : 500).end();
      if (!(error instanceof URIError)) console.error(error.message);
    });
  });
  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', resolve);
  });
  return {
    origin: `http://127.0.0.1:${server.address().port}`,
    close: () => new Promise((resolve, reject) => {
      server.close(error => error ? reject(error) : resolve());
      server.closeAllConnections();
    }),
  };
}
