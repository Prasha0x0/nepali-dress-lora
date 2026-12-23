import assert from 'node:assert/strict';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { buildHeaders, inspectHtml, renderHeaders } from '../scripts/build-headers.mjs';
import { serve } from '../scripts/serve.mjs';

test('external scripts and structured data pass both HTML parsing modes', () => {
  assert.deepEqual(inspectHtml('<script src="/theme-init.js"></script><script type="application/ld+json">{"@type":"Article"}</script>'), []);
});

test('inline code is rejected inside documents, templates, noscript and embedded HTML', () => {
  for (const html of [
    '<script>x()</script>', '<b onclick="">', '<b style="">',
    '<style>p{}</style>', '<script src="/file.js">x()</script>',
    '<template><script>x()</script></template>', '<noscript><p style="">Text</p></noscript>',
    '<iframe srcdoc="&lt;b onload=x()&gt;"></iframe>',
    '<script type="application/ld+json">{}</script><script type="application/ld+json">{</script>',
  ]) assert.ok(inspectHtml(html).length, html);
});

test('served publications revalidate and fingerprinted assets are immutable', async t => {
  const dist = await mkdtemp(join(tmpdir(), 'dress-headers-'));
  t.after(() => rm(dist, { recursive: true, force: true }));
  await assert.rejects(buildHeaders(dist), /No HTML/);
  for (const dir of ['paper', 'talk', '_astro']) await mkdir(join(dist, dir));
  for (const section of ['talk', 'paper']) {
    await writeFile(join(dist, section, `nepali-dress-${section}.pdf`), '%PDF');
  }
  await writeFile(join(dist, '_astro', 'app.hash.css'), '');
  const index = join(dist, 'index.html');
  await writeFile(index, '<h1>Publication</h1>');
  assert.equal(await buildHeaders(dist), 1);
  const server = await serve(dist);
  try {
    for (const route of ['/', '/paper/nepali-dress-paper.pdf', '/talk/nepali-dress-talk.pdf', '/_astro/app.hash.css']) {
      const res = await fetch(server.origin + route, { method: 'HEAD' });
      assert.equal(res.status, 200);
      assert.equal(res.headers.get('cache-control'), route.startsWith('/_astro/')
        ? 'public, max-age=31536000, immutable' : 'public, max-age=0, must-revalidate');
      const policy = res.headers.get('content-security-policy');
      assert.match(policy, /(?:^|; )style-src 'self';/);
      assert.match(policy, /(?:^|; )script-src 'self' 'wasm-unsafe-eval';/);
      assert.doesNotMatch(policy, /'unsafe-inline'/);
      assert.equal(res.headers.get('x-frame-options'), 'DENY');
      assert.equal(res.headers.get('x-content-type-options'), 'nosniff');
    }
  } finally {
    await server.close();
  }
  await writeFile(index, '<script>x()</script>');
  await assert.rejects(buildHeaders(dist), /inline script/);
  assert.equal(await readFile(join(dist, '_headers'), 'utf8'), renderHeaders());
});
