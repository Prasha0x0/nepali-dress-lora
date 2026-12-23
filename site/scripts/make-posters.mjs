// Still pictures of the 3D scenes: the posters that show first, and the link preview (og.jpg).
// use: npm run build && node scripts/make-posters.mjs [tier] && npm run build
import { mkdir, readFile } from 'node:fs/promises';
import { chromium } from 'playwright';
import sharp from 'sharp';
import { serve } from './serve.mjs';

const tier = process.argv[2] ?? 'high';
const only = process.argv[3]; // "og" makes only the link preview.
const { og_line } = JSON.parse(await readFile('src/data/strings.json', 'utf8'));
const out = 'src/assets/posters';
const shots = [
  ['courtyard', 'opening', 0], ['haku-patasi', 'haku', 0.05], ['trail', 'walk1', 0.4],
  ['gunyu-cholo', 'gunyu', 0.43], ['pass', 'walk2', 0.4], ['bakkhu', 'bakkhu', 0.43],
];
await mkdir(out, { recursive: true });
const server = await serve('dist');
const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });

async function open(width, height, scale) {
  const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: scale, bypassCSP: true });
  const page = await context.newPage();
  await page.goto(`${server.origin}/?gl=software&tier=${tier}`);
  // The film stands before the path. The full models load when the visitor starts to walk.
  await page.evaluate(() => { const start = document.querySelector('[data-act="opening"]'); scrollTo(0, start.getBoundingClientRect().top + scrollY + innerHeight * 0.3); });
  await page.waitForFunction(() => document.documentElement.dataset.world === 'ready'
    && document.querySelectorAll('.stage[data-ready]').length === 3 && [...window.__world.slots.values()].every((s) => s.dress && !s.lite && s.cloud), null, { timeout: 300_000 });
  return page;
}

async function place(page, act, q) {
  await page.evaluate(async ([act, q]) => {
    const el = document.querySelector(`[data-act="${act}"]`);
    scrollTo({ top: el.getBoundingClientRect().top + scrollY + q * (el.offsetHeight - innerHeight), behavior: 'instant' });
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    window.__world.snapshot();
    window.__world.snapshot();
  }, [act, q]);
  await page.waitForTimeout(500);
}

const hide = '.poster, .site-head, .path-rule, .journey, .sheet, footer { visibility: hidden !important; } .journey *, .sheet * { visibility: hidden !important; }';
for (const [name, width, height, scale] of only === 'og' ? [] : [['wide', 1440, 810, 1.34], ['tall', 390, 844, 2]]) {
  const page = await open(width, height, scale);
  await page.addStyleTag({ content: hide });
  for (const [key, act, q] of shots) {
    await place(page, act, q);
    await page.screenshot({ path: `${out}/${key}-${name}.jpg`, type: 'jpeg', quality: 86, timeout: 120_000 });
    console.log(key, name);
  }
  await page.context().close();
}

const page = await open(1200, 630, 1);
await page.addStyleTag({ content: `${hide} .og { position: fixed; z-index: 99; right: 60px; top: 150px; width: 560px; color: #fbf4e6; font: 400 76px/1.02 var(--display); letter-spacing: -.02em; }
.og p { font: 500 24px/1.45 var(--font); letter-spacing: 0; margin-top: 26px; } .og::before { content: ''; position: fixed; z-index: -1; inset: 0; background: linear-gradient(270deg, rgb(14 11 22 / .82), rgb(14 11 22 / .6) 45%, transparent 72%); }` });
await place(page, 'haku', 0.05);
await page.evaluate((line) => {
  const og = document.createElement('div');
  og.className = 'og';
  const text = document.createElement('p');
  text.textContent = line;
  og.append(document.querySelector('#site-title').textContent.trim(), text);
  document.body.append(og);
}, og_line);
await page.waitForTimeout(400);
const png = await page.screenshot({ timeout: 120_000 });
await sharp(png).jpeg({ quality: 84 }).toFile('public/og.jpg');
console.log('og.jpg');
await browser.close();
await server.close();
