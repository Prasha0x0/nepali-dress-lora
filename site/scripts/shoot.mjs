import { spawnSync } from 'node:child_process';
import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright';
import sharp from 'sharp';
import { deviceOptions as legacyOptions, softwareFlags } from './shoot-journey.mjs';
import { serve } from './serve.mjs';

export { softwareFlags };
export const routes = ['/', '/talk/', '/paper/', '/lab/', '/about/', '/404'];
export const presets = ['desktop', 'mobile'];
export const themes = ['light', 'dark'];
export const routeName = route => route === '/' ? 'home' : route.replaceAll('/', '');

export function deviceOptions(preset, phoneDpr = 2) {
  return legacyOptions(preset === 'mobile' ? 'phone' : preset, phoneDpr);
}

export function selected(value, allowed, flag) {
  if (value === undefined) return allowed;
  if (!allowed.includes(value)) throw new Error(`--${flag} expects ${allowed.join(', ')}`);
  return [value];
}

export async function withPreview(run) {
  const server = await serve('dist');
  try { return await run(server.origin); } finally { await server.close(); }
}

export async function withBrowser(run) {
  return withPreview(async origin => {
    const browser = await chromium.launch({ args: softwareFlags });
    try { return await run(origin, browser); } finally { await browser.close(); }
  });
}

export async function openPage(page, origin, route, query = '') {
  const response = await page.goto(origin + route + query);
  const status = response?.status();
  if (status !== (route === '/404' ? 404 : 200)) throw new Error(`${route} returned ${status}`);
  await page.evaluate(() => document.fonts.ready.then(() => true));
}

async function contactSheet(out, names, index) {
  const tiles = [];
  for (const name of names) {
    const thumbnail = await sharp(path.join(out, `${name}.png`), { limitInputPixels: false })
      .resize(240, 300, { fit: 'contain', background: '#efe8d8' }).png().toBuffer();
    const caption = Buffer.from(`<svg width="240" height="28"><rect width="240" height="28" fill="#fffdf7"/><text x="8" y="19" fill="#26231e" font-family="sans-serif" font-size="13">${name}</text></svg>`);
    const left = tiles.length / 2 % 4 * 240;
    const top = Math.floor(tiles.length / 8) * 328;
    tiles.push({ input: thumbnail, left, top }, { input: caption, left, top: top + 300 });
  }
  await sharp({ create: {
    width: Math.min(names.length, 4) * 240, height: Math.ceil(names.length / 4) * 328,
    channels: 3, background: '#efe8d8',
  } }).composite(tiles).png().toFile(path.join(out, `contact-${index}.png`));
}

async function shoot(args) {
  const { values } = parseArgs({ args, options: {
    route: { type: 'string' }, preset: { type: 'string' },
    theme: { type: 'string' }, steps: { type: 'string' },
  } });
  const steps = Number(values.steps ?? 1);
  if (values.steps !== undefined && (!Number.isInteger(steps) || steps < 2 || steps > 60)) {
    throw new Error('--steps expects an integer from 2 to 60');
  }
  const out = path.resolve('reports/shoot');
  await mkdir(out, { recursive: true });
  const names = [];
  await withBrowser(async (origin, browser) => {
    for (const route of selected(values.route, routes, 'route')) {
      for (const preset of selected(values.preset, presets, 'preset')) {
        for (const theme of selected(values.theme, themes, 'theme')) {
          const page = await browser.newPage({ ...deviceOptions(preset), colorScheme: theme });
          try {
            await openPage(page, origin, route, route === '/' ? '?gl=software&film=0&tier=low' : '');
            await page.evaluate(async () => {
              for (const img of document.images) img.loading = 'eager';
              await Promise.all([...document.images].filter(img => img.currentSrc || img.src).map(img => img.decode()));
            });
            for (let i = 0; i < steps; i++) {
              if (steps > 1) {
                await page.evaluate(fraction => scrollTo({
                  top: (document.documentElement.scrollHeight - innerHeight) * fraction, behavior: 'instant',
                }), i / (steps - 1));
              }
              await page.evaluate(async () => { await window.__world?.snapshot?.(); });
              await page.waitForTimeout(550);
              const name = [routeName(route), preset, theme, steps === 1 ? 'full' : i + 1].join('-');
              await page.screenshot({ path: path.join(out, `${name}.png`), fullPage: steps === 1,
                scale: 'css', timeout: 60_000 });
              names.push(name);
            }
          } finally { await page.close(); }
        }
      }
    }
  });
  for (let i = 0; i < names.length; i += 32) await contactSheet(out, names.slice(i, i + 32), 1 + i / 32);
  console.log(out);
}

if (import.meta.main) {
  const args = process.argv.slice(2);
  // Existing capture commands have a positional output directory.
  const { positionals } = parseArgs({ args, strict: false, allowPositionals: true, options:
    Object.fromEntries(['route', 'preset', 'theme', 'steps', 'only', 'tier', 'shots', 'phone-dpr', 'size']
      .map(key => [key, { type: 'string' }])) });
  if (positionals.length) {
    const legacy = fileURLToPath(new URL('./shoot-journey.mjs', import.meta.url));
    const result = spawnSync(process.execPath, [legacy, ...args], { stdio: 'inherit' });
    if (result.error) throw result.error;
    process.exitCode = result.status ?? 1;
  } else await shoot(args);
}
