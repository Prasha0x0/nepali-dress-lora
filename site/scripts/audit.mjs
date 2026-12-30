import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { parseArgs } from 'node:util';
import AxeBuilder from '@axe-core/playwright';
import { chromium } from 'playwright';
import { launch } from 'chrome-launcher';
import lighthouse from 'lighthouse';
import desktopConfig from 'lighthouse/core/config/desktop-config.js';
import { PDFDocument } from 'pdf-lib';
import {
  deviceOptions, openPage, presets, routeName, routes, selected,
  themes, withBrowser, withPreview,
} from './shoot.mjs';

const { values } = parseArgs({ options: {
  only: { type: 'string' }, route: { type: 'string' }, preset: { type: 'string' },
} });
const checks = selected(values.only, ['axe', 'layout', 'scripts', 'lighthouse'], 'only');
const pages = selected(values.route, routes, 'route');
const devices = selected(values.preset, presets, 'preset');
if (values.only === 'lighthouse' && values.route === '/404') throw new Error('Lighthouse needs an indexable page');

const labs = ['read-the-cloth', 'be-the-judge', 'every-prompt', 'cloth-to-noise', 'fewer-threads', 'say-it-in-nepali'];
const tags = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22a', 'wcag22aa'];
const failures = [];
const passed = [];
await mkdir('reports', { recursive: true });
const save = (name, data) => writeFile(`reports/${name}.json`, JSON.stringify(data, null, 2) + '\n', 'utf8');
const json = async name => JSON.parse(await readFile(`src/data/${name}.json`, 'utf8'));
async function check(label, run) {
  try {
    await run();
    passed.push(label);
    console.log(`Passed ${label}`);
  } catch (error) {
    failures.push({ label, error: error.stack ?? String(error) });
    console.error(`${label}: ${error.message}`);
    await save(`failure-${label}`, failures.at(-1));
  }
}

async function settle(page) {
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  // Text that still fades in has no final contrast.
  await page.evaluate(() => Promise.all(document.getAnimations()
    .filter(animation => Number.isFinite(animation.effect?.getComputedTiming().endTime))
    .map(animation => animation.finished.catch(() => {}))).then(() => {}));
}

async function focusWalk(page) {
  const seen = new Set();
  const limit = await page.locator('*').count() + 2;
  for (let i = 0; i < limit; i++) {
    await page.keyboard.press('Tab');
    const item = await page.evaluate(async () => {
      let el = document.activeElement;
      while (el?.shadowRoot?.activeElement) el = el.shadowRoot.activeElement;
      if (!el || el === document.body || el === document.documentElement) return null;
      window.__auditFocus ??= new Map();
      if (!window.__auditFocus.has(el)) window.__auditFocus.set(el, window.__auditFocus.size);
      const look = () => {
        const r = el.getBoundingClientRect();
        return el.checkVisibility({ opacityProperty: true, visibilityProperty: true }) &&
          r.width && r.height && r.right > 0 && r.left < innerWidth && r.bottom > 0 && r.top < innerHeight &&
          !el.closest('[inert],[aria-hidden="true"]') && !/inset\(50%\)/.test(getComputedStyle(el).clipPath);
      };
      // The browser scrolls to the focus, and parts that load on the way can move it. Give a slow runner one second.
      const frame = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      let visible = look();
      for (const end = performance.now() + 1000; !visible && performance.now() < end; visible = look()) await frame();
      return { id: window.__auditFocus.get(el), visible, html: el.outerHTML.slice(0, 180) };
    });
    if (!item) {
      if (seen.size) return;
      continue;
    }
    assert.ok(item.visible, `Invisible focus on ${item.html}`);
    if (seen.has(item.id)) {
      assert.equal(item.id, 0, `Tab cycle at ${item.html}`);
      return;
    }
    seen.add(item.id);
  }
  throw new Error('Could not complete the tab cycle');
}

async function staticPage(page, route) {
  const main = page.locator('main');
  await main.getByRole('heading', { level: 1 }).first().waitFor();
  assert.ok((await main.innerText()).trim().length > 40, 'Missing readable page content');
  for (const summary of await main.locator('details:not([open]) > summary').all()) {
    if (await summary.isVisible()) await summary.click();
  }
  if (route === '/') {
    const [{ models }, words] = await Promise.all([json('models'), json('part-text')]);
    const normalize = text => text.normalize('NFC').replace(/\s+/gu, ' ').trim();
    const text = normalize(await main.innerText());
    assert.ok(models.length, 'Empty dress manifest');
    for (const model of models) for (const part of model.parts) {
      if (part.kind === 'figure') continue;
      const sentence = words[model.id]?.[part.id]?.sentence;
      assert.ok(sentence && text.includes(normalize(sentence)), `Missing ${model.id}/${part.id} description`);
    }
  }
  if (route === '/lab/') for (const id of labs) {
    const root = main.locator(`[data-lab="${id}"]`);
    await root.getByRole('heading').first().waitFor();
    assert.ok((await root.innerText()).trim().length > (await root.getByRole('heading').first().innerText()).length);
    assert.equal(await root.locator('.js-only:visible').count(), 0, id);
  }
  if (route === '/talk/') {
    const slides = main.locator('[data-slide]:visible');
    assert.equal(await slides.count(), 16);
    for (const slide of await slides.all()) await slide.getByRole('heading').first().waitFor();
  }
}

async function talkStates(page, visit) {
  const slides = page.locator('[data-slide]');
  assert.equal(await slides.count(), 16);
  const visible = page.locator('[data-slide]:visible');
  const at = async index => {
    await slides.nth(index).waitFor();
    assert.equal(await visible.count(), 1, `Slide ${index + 1}`);
  };
  await at(0);
  for (let i = 0; i < await slides.count(); i++) {
    if (i) await page.keyboard.press('ArrowRight');
    await at(i);
    await visit(`slide-${i + 1}`);
  }
  await page.keyboard.press('Home');
  await at(0);
  await page.keyboard.press('End');
  await at(15);
  await page.keyboard.press('Home');
  await at(0);
  const button = pattern => page.getByRole('button', { name: pattern }).filter({ visible: true }).first();
  async function command(pattern, label) {
    const target = button(pattern);
    if (!(await target.isVisible()) && await button(/more/i).isVisible()) {
      await button(/more/i).click();
      await visit(`more-${label}`);
    }
    await target.click();
  }
  await command(/overview/i, 'overview');
  const id = await slides.nth(7).getAttribute('id');
  const link = page.locator(`a[href$="#${id}"]:visible`).last();
  const overview = page.getByRole('dialog').filter({ visible: true }).last();
  await visit('overview');
  if (await link.count()) await link.click();
  else await overview.getByRole('button', { name: /\b8\b/ }).click();
  await at(7);
  await command(/notes/i, 'notes');
  await visit('notes-open');
  await page.keyboard.press('Escape');
  await at(7);
  await command(/full\s*screen/i, 'fullscreen');
  await page.waitForFunction(() => !!document.fullscreenElement);
  await visit('fullscreen');
  await page.evaluate(() => document.exitFullscreen());
  await at(7);
}

async function changeRange(root, end) {
  const slider = root.getByRole('slider').first();
  await slider.focus();
  await slider.press(end ? 'End' : 'Home');
  assert.ok(await slider.evaluate((el, last) =>
    el.valueAsNumber === Number(last ? el.max || 100 : el.min || 0), end), 'Slider did not reach its endpoint');
}

async function chooseAnswer(root, pattern) {
  const choice = root.getByRole('radio', { name: pattern })
    .or(root.getByRole('button', { name: pattern })).first();
  if (await choice.count()) {
    await choice.focus();
    await choice.press('Space');
  } else {
    const select = root.getByRole('combobox').first();
    const option = select.getByRole('option', { name: pattern }).first();
    await select.selectOption({ label: await option.innerText() });
  }
  const reveal = root.getByRole('button', { name: /reveal|check|submit|compare|show.*(?:answer|score)/i }).first();
  if (await reveal.isVisible() && await reveal.isEnabled()) await reveal.click();
}

async function uploadCheck(page, root) {
  await changeRange(root, false);
  const bytes = await page.evaluate(() => {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 64;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#0cdf26';
    ctx.fillRect(0, 0, 64, 64);
    return canvas.toDataURL().split(',')[1];
  });
  await page.waitForLoadState('networkidle');
  const requests = [];
  const record = req => { if (/^https?:/.test(req.url())) requests.push(req.url()); };
  page.on('request', record);
  try {
    await root.locator('input[type="file"]').setInputFiles({
      name: 'green.png', mimeType: 'image/png', buffer: Buffer.from(bytes, 'base64'),
    });
    await page.waitForFunction(() => [...document.querySelectorAll('[data-lab="cloth-to-noise"] canvas')].some(canvas => {
      const pixel = canvas.getContext('2d')?.getImageData(canvas.width >> 1, canvas.height >> 1, 1, 1).data;
      return pixel && pixel[0] === 12 && pixel[1] === 223 && pixel[2] === 38;
    }));
    assert.deepEqual(requests, [], 'Selecting a local photo started a network request');
  } finally { page.off('request', record); }
}

async function labStates(page, visit) {
  for (const id of labs) {
    const root = page.locator(`[data-lab="${id}"]`);
    await root.scrollIntoViewIfNeeded();
    await page.waitForLoadState('networkidle');
    await visit(`${id}-initial`, root);
    if (id === 'read-the-cloth' || id === 'be-the-judge') {
      const previous = await root.innerText();
      if (id === 'be-the-judge' && await root.getByRole('slider').count()) {
        await changeRange(root, true);
        await root.getByRole('button', { name: /reveal|check|submit|compare|show/i }).first().click();
      } else await chooseAnswer(root, id === 'read-the-cloth' ? /haku patasi/i : /\b3\b/);
      await page.waitForFunction(({ id, previous }) =>
        document.querySelector(`[data-lab="${id}"]`).innerText !== previous, { id, previous });
      await visit(`${id}-result`, root);
      const next = root.getByRole('button', { name: /next|another|again/i }).first();
      await next.click();
      await visit(`${id}-next`, root);
    } else if (id === 'every-prompt') {
      for (const select of await root.getByRole('combobox').all()) {
        const options = select.locator('option:enabled');
        assert.ok(await options.count() > 1, 'Empty filter');
        await select.selectOption({ value: await options.last().evaluate(el => el.value) });
      }
      const groups = root.getByRole('radiogroup');
      for (const group of await groups.all()) await group.getByRole('radio').last().press('Space');
      const prompt = root.locator('[data-prompt]:visible,[data-prompt-id]:visible')
        .or(root.getByRole('button', { name: /prompt/i })).first();
      if (await prompt.count()) await prompt.click();
      else {
        const option = root.locator('button:visible,[tabindex="0"]:visible').last();
        await option.focus();
        await option.press('Enter');
      }
      await visit('filtered-prompt', root);
    } else if (id === 'say-it-in-nepali') {
      const dictionary = await json('lab/words');
      const word = dictionary.find(([english, devanagari, roman]) => english && devanagari.length && roman.length);
      assert.ok(word, 'No bilingual entry');
      const input = root.getByRole('textbox').first();
      for (const [label, value] of [['nepali', word[1][0]], ['roman', word[2][0]], ['mixed', `${word[1][0]} xyzzy`]]) {
        await input.fill(value);
        await root.getByText(word[0], { exact: false }).filter({ visible: true }).last().waitFor();
        await visit(label, root);
      }
      await input.fill('');
      await visit('empty-input', root);
    } else {
      for (const end of [false, true]) {
        await changeRange(root, end);
        await visit(`${id}-${end ? 'maximum' : 'minimum'}`, root);
      }
      if (id === 'cloth-to-noise') {
        await uploadCheck(page, root);
        await visit('local-photo', root);
      }
    }
  }
}

async function filmChecks(page, origin) {
  // Use the public capture API to identify a mounted player in either renderer.
  const range = page.locator('#film input[type=range]').first();
  const play = page.locator('#film').getByRole('button', { name: /play|resume/i }).first();
  const pause = page.locator('#film').getByRole('button', { name: /pause/i }).first();
  for (const query of ['?film=lite', '?gl=software&tier=low']) {
    await openPage(page, origin, '/', query);
    await pause.waitFor();
    const moves = async () => {
      const start = await range.inputValue();
      await page.waitForFunction(start => document.querySelector('#film input[type=range]').value !== start, start,
        { timeout: 60_000 });
    };
    await moves();
    await pause.click();
    await play.waitFor();
    const held = await range.inputValue();
    await page.waitForTimeout(500);
    assert.equal(await range.inputValue(), held);
    await page.reload();
    await play.waitFor();
    assert.equal(await page.evaluate(() => localStorage.getItem('dress-film')), 'paused');
    await range.focus();
    await range.press('ArrowRight');
    await play.click();
    await moves();
  }
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.reload();
  const still = async expected => page.waitForFunction(value =>
    document.documentElement.hasAttribute('data-still') === value, expected);
  // Everything plays by default, also with this setting. The button pauses it, and the choice stays.
  await still(false);
  const header = page.locator('header');
  await header.getByRole('button', { name: /animation/i }).click();
  await still(true);
  await page.reload();
  await still(true);
  await header.getByRole('button', { name: /animation/i }).click();
  await still(false);
}

async function httpChecks(origin, route) {
  const missing = await fetch(origin + '/missing-release-check/');
  assert.equal(missing.status, 404);
  assert.match(await missing.text(), /404|not found/i);
  const paths = [route];
  if (route === '/talk/' || route === '/paper/') paths.push(`${route}nepali-dress-${routeName(route)}.pdf`);
  for (const name of paths) {
    const res = await fetch(origin + name);
    assert.equal(res.status, name === '/404' ? 404 : 200, name);
    const h = res.headers;
    assert.equal(h.get('cache-control'), 'public, max-age=0, must-revalidate');
    assert.equal(h.get('x-frame-options'), 'DENY');
    assert.equal(h.get('x-content-type-options'), 'nosniff');
    assert.equal(h.get('referrer-policy'), 'strict-origin-when-cross-origin');
    assert.match(h.get('strict-transport-security') ?? '', /max-age=31536000/);
    for (const feature of ['camera', 'microphone', 'geolocation', 'payment', 'usb']) {
      assert.ok(h.get('permissions-policy')?.includes(`${feature}=()`));
    }
    const rules = h.get('content-security-policy')?.split(';').map(rule => rule.trim()) ?? [];
    for (const rule of [
      "default-src 'none'", "script-src 'self' 'wasm-unsafe-eval'", "style-src 'self'",
      "img-src 'self' blob: data:", "font-src 'self'", "connect-src 'self' blob:", "manifest-src 'self'",
      "base-uri 'none'", "form-action 'none'", "frame-ancestors 'none'", "object-src 'none'", 'upgrade-insecure-requests',
    ]) assert.ok(rules.includes(rule), rule);
    if (name.endsWith('.pdf')) {
      assert.match(h.get('content-type'), /^application\/pdf/);
      const pdf = await PDFDocument.load(await res.arrayBuffer());
      assert.ok(pdf.getPageCount() > 0);
      assert.equal(pdf.getAuthor(), 'Prashansa Tuladhar');
      if (route === '/talk/') assert.equal(pdf.getPageCount(), 16);
    } else {
      const css = (await res.text()).match(/href=["'](\/_astro\/[^"']+\.css)["']/)?.[1];
      assert.ok(css, `${name} has no built stylesheet`);
      const asset = await fetch(origin + css, { method: 'HEAD' });
      assert.equal(asset.status, 200);
      assert.equal(asset.headers.get('cache-control'), 'public, max-age=31536000, immutable');
    }
  }
}

async function runPage(browser, origin, part, route, preset, width, theme, mode, label) {
  const options = deviceOptions(preset);
  // The accessibility scan needs a page of a context of its own.
  const context = await browser.newContext({
    ...options, viewport: { ...options.viewport, width }, colorScheme: theme, serviceWorkers: 'block',
    reducedMotion: mode === 'still' || part === 'layout' ? 'reduce' : 'no-preference',
    javaScriptEnabled: mode !== 'static',
  });
  // A still page is the choice of the visitor, not of the system. The script checks see what the system setting alone does.
  if ((mode === 'still' && part !== 'scripts') || part === 'layout') await context.addInitScript(() => { try { localStorage.setItem('dress-still', '1'); } catch { /* No storage. */ } });
  const page = await context.newPage();
  page.setDefaultTimeout(15_000);
  const errors = [];
  const expected404 = url => route === '/404' && url === origin + '/404';
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', msg => {
    if (msg.type() === 'error' && !(expected404(msg.location().url) && /\b404\b/.test(msg.text()))) errors.push(msg.text());
  });
  page.on('response', res => {
    if (res.status() >= 400 && !(expected404(res.url()) && res.status() === 404)) errors.push(`${res.status()} ${res.url()}`);
  });
  page.on('requestfailed', req => {
    if (req.failure()?.errorText !== 'net::ERR_ABORTED') errors.push(`Failed request ${req.url()}`);
  });
  await page.route(/^https?:/, request => {
    if (new URL(request.request().url()).origin === origin) return request.continue();
    errors.push(`Remote request ${request.request().url()}`);
    return request.abort();
  });
  async function visit(state, root) {
    await settle(page);
    if (part === 'axe') {
      let scan = new AxeBuilder({ page }).withTags(tags);
      if (root) scan = scan.include(`[data-lab="${await root.getAttribute('data-lab')}"]`);
      const { violations } = await scan.analyze();
      if (violations.length) {
        await save(`${label}-${state}`, violations);
        throw new Error(`${state}: ${violations.map(issue => issue.id).join(', ')}`);
      }
    }
    if (part === 'layout') {
      const measured = await page.evaluate(() => Math.max(document.documentElement.scrollWidth, document.body.scrollWidth));
      assert.ok(measured <= width + 1, `${state} is ${measured}px wide at ${width}px`);
    }
  }

  try {
    const query = route === '/' && mode !== 'static' ? '?film=0&gl=software&tier=low' : '';
    await openPage(page, origin, route, query);
    if (mode === 'static') await staticPage(page, route);
    else {
      if (query) {
        await page.waitForFunction(() => typeof window.__film?.seek === 'function', null, { timeout: 90_000 });
        await page.evaluate(() => window.__film.seek(0));
      }
      await visit('initial');
      if (route === '/talk/') await talkStates(page, visit);
      if (route === '/lab/') await labStates(page, visit);
      if (part === 'scripts') {
        if (route === '/') await filmChecks(page, origin);
        await openPage(page, origin, route, query);
        // All pieces open by themselves, without a scroll.
        if (route === '/lab/') await page.waitForFunction(() => !document.querySelector('[data-lab]:not([data-ready])'), null, { timeout: 20_000 });
        await focusWalk(page);
      }
    }
    assert.deepEqual(errors, [], label);
  } finally { await context.close(); }
}

async function transfer(browser, origin) {
  const page = await browser.newPage(deviceOptions('desktop'));
  try {
    const cdp = await page.context().newCDPSession(page);
    const active = new Map();
    const bytes = new Map();
    const count = (type, length) => bytes.set(type, (bytes.get(type) ?? 0) + Math.max(length ?? 0, 0));
    cdp.on('Network.requestWillBeSent', event => {
      if (event.redirectResponse) count(active.get(event.requestId) ?? 'Other', event.redirectResponse.encodedDataLength);
      if (/^https?:/.test(event.request.url)) active.set(event.requestId, event.type ?? 'Other');
    });
    cdp.on('Network.loadingFinished', event => {
      if (active.has(event.requestId)) count(active.get(event.requestId), event.encodedDataLength);
      active.delete(event.requestId);
    });
    await cdp.send('Network.enable');
    const totals = () => ({ bytesByType: Object.fromEntries(bytes), totalBytes: [...bytes.values()].reduce((a, b) => a + b, 0) });
    await openPage(page, origin, '/', '?gl=software&tier=mid&film=0');
    await page.waitForFunction(() => document.documentElement.dataset.world === 'ready', null, { timeout: 120_000 });
    await page.waitForLoadState('networkidle');
    const firstLoad = totals();
    for (let i = 0; ; i++) {
      assert.ok(i < 2000, 'Journey never reached the footer');
      const moved = await page.evaluate(() => {
        const before = scrollY;
        scrollBy({ top: innerHeight * 0.75, behavior: 'instant' });
        return before !== scrollY;
      });
      if (!moved) break;
      await page.waitForTimeout(200);
    }
    await page.waitForLoadState('networkidle');
    await save('transfer', { unit: 'bytes', tier: 'mid', firstLoad, fullJourney: totals() });
  } finally { await page.close(); }
}

async function scores(origin, route, preset) {
  const gates = { performance: 95, accessibility: 100, 'best-practices': 100, seo: 100 };
  const runs = [];
  const label = `lighthouse-${routeName(route)}-${preset}`;
  for (let i = 0; i < 3; i++) {
    const chrome = await launch({
      chromePath: chromium.executablePath(), chromeFlags: ['--headless', '--disable-dev-shm-usage',
        // No flags for software graphics here: they slow down each paint, and no visitor has them.
        ...(process.getuid?.() === 0 || process.env.CI ? ['--no-sandbox'] : [])],
    });
    try {
      const result = await lighthouse(origin + route, {
        port: chrome.port, output: 'json', logLevel: 'error', onlyCategories: Object.keys(gates),
      }, preset === 'desktop' ? desktopConfig : undefined);
      assert.ok(result?.lhr);
      await save(`${label}-${i + 1}`, result.lhr);
      assert.ok(!result.lhr.runtimeError, result.lhr.runtimeError?.message);
      assert.equal(new URL(result.lhr.finalDisplayedUrl).pathname, route);
      runs.push(result.lhr.categories);
    } finally { await chrome.kill(); }
  }
  for (const [category, minimum] of Object.entries(gates)) {
    const scores = runs.map(run => run[category]?.score);
    assert.ok(scores.every(Number.isFinite), category);
    const median = 100 * scores.sort((a, b) => a - b)[1];
    assert.ok(median >= minimum, `${category} median ${median} is below ${minimum}`);
  }
}

for (const part of checks) {
  if (part === 'lighthouse') {
    await withPreview(async origin => {
      for (const route of pages.filter(route => route !== '/404')) for (const preset of devices) {
        await check(`${part}-${routeName(route)}-${preset}`, () => scores(origin, route, preset));
      }
    });
    continue;
  }
  await withBrowser(async (origin, browser) => {
    for (const route of pages) {
      if (part === 'scripts') await check(`http-${routeName(route)}`, () => httpChecks(origin, route));
      for (const preset of devices) {
        const widths = part === 'layout' ? (preset === 'desktop' ? [768, 1024, 1440] : [320, 360, 390])
          : [deviceOptions(preset).viewport.width];
        const modes = part === 'scripts' ? ['static', route === '/' ? 'still' : 'active'] : ['active'];
        for (const theme of part === 'axe' ? themes : ['light']) for (const width of widths) for (const mode of modes) {
          const label = [part, routeName(route), preset, width, theme, mode].join('-');
          await check(label, () => runPage(browser, origin, part, route, preset, width, theme, mode, label));
        }
        if (part === 'scripts' && route === '/' && preset === 'desktop') {
          await check('transfer', () => transfer(browser, origin));
        }
      }
    }
  });
}
await save(`summary-${values.only ?? 'all'}-${values.route ? routeName(values.route) : 'all'}-${values.preset ?? 'all'}`,
  { passed, failures });
if (failures.length) process.exitCode = 1;
