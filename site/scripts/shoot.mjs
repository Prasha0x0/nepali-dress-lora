import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright';
import { serve } from './serve.mjs';

const opening = '[data-act="opening"], #opening';
const haku = '[data-act="haku"], [data-act="haku-patasi"], #haku-patasi, #haku';
const walk1 = '[data-act="walk1"], #walk1';
const gunyu = '[data-act="gunyu"], [data-act="gunyu-cholo"], #gunyu-cholo, #gunyu';
const walk2 = '[data-act="walk2"], #walk2';
const bakkhu = '[data-act="bakkhu"], #bakkhu';

const stops = [
  { name: 'opening-0', selector: opening, progress: 0 },
  { name: 'opening-35', selector: opening, progress: 0.35 },
  { name: 'opening-65', selector: opening, progress: 0.65 },
  { name: 'opening-90', selector: opening, progress: 0.9 },
  { name: 'haku-whole', selector: haku, progress: 0.08 },
  { name: 'haku-30', selector: haku, progress: 0.3 },
  { name: 'haku-part', selector: haku, progress: 0.3, click: '.stage-chips [data-part]:visible' },
  { name: 'walk1-enter', selector: walk1, enter: 0.5 },
  { name: 'walk1-60', selector: walk1, progress: 0.6 },
  { name: 'gunyu-20', selector: gunyu, progress: 0.2 },
  { name: 'gunyu-whole', selector: gunyu, progress: 0.46 },
  { name: 'gunyu-70', selector: gunyu, progress: 0.7 },
  { name: 'walk2-enter', selector: walk2, enter: 0.5 },
  { name: 'bakkhu-20', selector: bakkhu, progress: 0.2 },
  { name: 'bakkhu-whole', selector: bakkhu, progress: 0.46 },
  { name: 'bakkhu-70', selector: bakkhu, progress: 0.7 },
  ...['noise', 'paper', 'results', 'gallery', 'sources'].map(name => ({
    name, selector: `[data-act="${name}"], #${name}`, progress: 0,
  })),
  ...[0, 1, 2].map(viewport => ({ name: `paper-${viewport + 1}`, route: '/paper/', viewport })),
  { name: '404', route: '/404', viewport: 0 },
];

export const softwareFlags = ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'];
export function deviceOptions(device, phoneDpr = 2) {
  const phone = device === 'phone';
  return {
    viewport: phone ? { width: 390, height: 844 } : { width: 1440, height: 860 },
    isMobile: phone, hasTouch: phone, deviceScaleFactor: phone ? phoneDpr : 1,
  };
}

function choice(name, value, allowed) {
  if (!allowed.includes(value)) throw new Error(`--${name} must be one of ${allowed.join(', ')}`);
  return value;
}

async function main() {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      tier: { type: 'string', default: 'mid' },
      only: { type: 'string' },
      theme: { type: 'string', default: 'light' },
      shots: { type: 'string' },
      'phone-dpr': { type: 'string', default: '2' },
      size: { type: 'string' },
    },
  });
  if (positionals.length !== 1) throw new Error('Expected one output directory');
  const [dir] = positionals;
  const tier = choice('tier', values.tier, ['low', 'mid', 'high']);
  const theme = choice('theme', values.theme, ['light', 'dark']);
  const devices = values.only === undefined ? ['desk', 'phone'] : [choice('only', values.only, ['desk', 'phone'])];
  const phoneDpr = Number(values['phone-dpr']);
  if (!Number.isFinite(phoneDpr) || phoneDpr <= 0) throw new Error('Expected a positive --phone-dpr');
  const selected = values.shots?.split(',').map(name => choice('shots', name.trim(), stops.map(stop => stop.name)));
  const shots = stops.filter(stop => !selected || selected.includes(stop.name));
  await mkdir(dir, { recursive: true });
  const server = await serve('dist');
  let browser;
  try {
    browser = await chromium.launch({ args: softwareFlags });
    for (const device of devices) {
      const context = await browser.newContext({ ...deviceOptions(device, phoneDpr),
        ...(values.size ? { viewport: { width: Number(values.size.split('x')[0]), height: Number(values.size.split('x')[1]) } } : {}), colorScheme: theme });
      try {
        const page = await context.newPage();
        page.on('console', msg => {
          if (msg.type() === 'error') console.error(`${device} console ${msg.text()}`);
        });
        page.on('pageerror', error => {
          process.exitCode = 1;
          console.error(`${device} page error ${error.stack ?? error}`);
        });
        page.on('requestfailed', req => console.error(`${device} ${req.url()} ${req.failure()?.errorText}`));
        await page.exposeBinding('reportShotCsp', (_, info) => {
          process.exitCode = 1;
          console.error(`${device} CSP ${info}`);
        });
        await page.addInitScript(() => {
          document.addEventListener('securitypolicyviolation', event => {
            window.reportShotCsp(`${event.effectiveDirective} ${event.blockedURI} ${event.sourceFile}:${event.lineNumber}`);
          });
        });
        let previous;
        for (const stop of shots) {
          const route = stop.route ?? '/';
          if (route !== previous) {
            const url = new URL(route, server.origin);
            if (route === '/') url.search = new URLSearchParams({ gl: 'software', tier }).toString();
            const response = await page.goto(url.href);
            if (!response || (!response.ok() && !(route === '/404' && response.status() === 404))) {
              throw new Error(`Navigation failed for ${url}`);
            }
            await page.evaluate(theme => { document.documentElement.dataset.theme = theme; }, theme);
            if (route === '/') {
              await page.evaluate(() => scrollTo(0, innerHeight * 0.3)); // The other dresses load when the visitor starts to walk.
              await page.waitForFunction(() => document.documentElement.dataset.world === 'ready'
                && document.querySelectorAll('.stage[data-ready]').length === 3, null, { timeout: 240_000 });
            }
            await page.evaluate(() => document.fonts.ready.then(() => true));
            previous = route;
          }
          if (stop.selector) {
            const section = page.locator(stop.selector).first();
            await section.evaluate((el, stop) => {
              const rect = el.getBoundingClientRect();
              const offset = stop.enter === undefined
                ? stop.progress * (rect.height - innerHeight)
                : -innerHeight * stop.enter;
              scrollTo({ top: scrollY + rect.top + offset, behavior: 'instant' });
            }, stop);
          } else {
            await page.evaluate(n => scrollTo({ top: n * innerHeight, behavior: 'instant' }), stop.viewport);
          }
          await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve(true)))));
          if (stop.click) {
            const local = page.locator(stop.selector).first().locator(stop.click).first();
            await (await local.count() ? local : page.locator(stop.click).first()).click();
          }
          await page.evaluate(async () => { await window.__world?.snapshot?.(); });
          await page.waitForTimeout(600);
          const filename = path.join(dir, `${device}-${theme}-${tier}-${stop.name}.jpg`);
          await page.screenshot({ path: filename, type: 'jpeg', quality: 80, timeout: 60_000 });
          console.log(filename);
        }
      } finally {
        await context.close();
      }
    }
  } finally {
    try { await browser?.close(); } finally { await server.close(); }
  }
}

if (import.meta.main) await main();
