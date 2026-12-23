// The first frame of the opening film as a still picture. It shows before the film starts, and without scripts.
// use: npm run build && node scripts/make-film-poster.mjs [second] && npm run build
import { mkdir } from 'node:fs/promises';
import { chromium } from 'playwright';
import sharp from 'sharp';
import { serve } from './serve.mjs';

const second = Number(process.argv[2] ?? 0), out = 'src/assets/film';
await mkdir(out, { recursive: true });
const server = await serve('dist');
const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
await Promise.all([['wide', 1440, 810, 1.34], ['tall', 390, 844, 2]].map(async ([name, width, height, scale]) => {
  const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: scale, bypassCSP: true });
  const page = await context.newPage();
  await page.goto(`${server.origin}/?film=${second}&gl=software&tier=high`);
  await page.waitForFunction(() => window.__film && window.__world?.has(1), null, { timeout: 200_000 });
  await page.evaluate((s) => window.__film.seek(s), second);
  await page.addStyleTag({ content: '.poster, .film-copy, .film-bar, .site-head, .path-rule, .journey > :not(.film), .sheet, footer { visibility: hidden !important; } * { transition: none !important; }' });
  await page.evaluate(() => { const w = window.__world; for (let i = 0; i < 3; i++) w.snapshot(); w.setClock(0); w.snapshot(); });
  await page.waitForTimeout(800);
  const png = await page.screenshot({ timeout: 120_000 });
  const { size } = await sharp(png).jpeg({ quality: 88, mozjpeg: true }).toFile(`${out}/poster-${name}.jpg`);
  console.log(name, size);
}));
await browser.close();
await server.close();
