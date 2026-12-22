import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright';
import AxeBuilder from '@axe-core/playwright';
import lighthouse from 'lighthouse';
import desktopConfig from 'lighthouse/core/config/desktop-config.js';
import * as chromeLauncher from 'chrome-launcher';
import { filesBelow } from './build-headers.mjs';
import { deviceOptions, softwareFlags } from './shoot.mjs';
import { serve } from './serve.mjs';

const routes = ['/', '/paper/', '/404'];
const tags = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22a', 'wcag22aa'];
const reports = path.resolve('reports');
const errors = [];
const overview = [];
const slug = route => route === '/' ? 'home' : route.replaceAll('/', '');
const save = (name, value) => writeFile(path.join(reports, name), JSON.stringify(value, null, 2) + '\n', 'utf8');

async function check(label, operation) {
  try {
    await operation();
  } catch (error) {
    errors.push({ label, message: error.message });
    console.error(`${label} failed: ${error.message.split('\n')[0]}`);
  }
}

async function open(page, origin, route, query = '?gl=off') {
  const response = await page.goto(`${origin}${route}${query}`, { waitUntil: 'load' });
  if (!response || (!response.ok() && !(route === '/404' && response.status() === 404))) {
    throw new Error(`HTTP ${response?.status() ?? 'navigation failure'}`);
  }
  await page.evaluate(async () => { await document.fonts.ready; });
}

async function withPage(browser, options, run) {
  const context = await browser.newContext(options);
  try {
    await run(await context.newPage());
  } finally {
    await context.close();
  }
}

async function accessibility(browser, origin) {
  for (const device of ['desk', 'phone']) {
    for (const theme of ['light', 'dark']) {
      for (const route of routes) {
        const name = `axe-${slug(route)}-${theme}-${device}`;
        await check(name, () => withPage(browser, { ...deviceOptions(device), colorScheme: theme }, async page => {
          await open(page, origin, route);
          await page.evaluate(theme => { document.documentElement.dataset.theme = theme; }, theme);
          const result = await new AxeBuilder({ page }).withTags(tags).analyze();
          await save(`${name}.json`, result);
          overview.push([name, result.violations.length]);
          if (result.violations.length) throw new Error(result.violations.map(item => item.id).join(', '));
        }));
      }
    }
  }
}

async function layout(browser, origin) {
  for (const width of [320, 360, 390, 768, 1024, 1440]) {
    for (const route of routes) {
      await check(`overflow ${route} ${width}px`, () => withPage(browser, {
        viewport: { width, height: 844 }, isMobile: width < 768,
      }, async page => {
        await open(page, origin, route);
        const measured = await page.evaluate(() => Math.max(document.documentElement.scrollWidth, document.body.scrollWidth));
        if (measured > width + 1) throw new Error(`Content is ${measured}px wide`);
      }));
    }
  }
}

async function focusWalk(page) {
  const seen = new Set();
  const limit = await page.locator('*').count() + 2;
  for (let i = 0; i < limit; i++) {
    await page.keyboard.press('Tab');
    const item = await page.evaluate(() => {
      let el = document.activeElement;
      while (el?.shadowRoot?.activeElement) el = el.shadowRoot.activeElement;
      if (!el || el === document.body || el === document.documentElement) return null;
      const box = el.getBoundingClientRect();
      const css = getComputedStyle(el);
      const visible = el.checkVisibility({ opacityProperty: true, visibilityProperty: true }) &&
        box.width > 0 && box.height > 0 && box.right > 0 && box.left < innerWidth &&
        box.bottom > 0 && box.top < innerHeight && !el.closest('[inert], [aria-hidden="true"]') &&
        !/inset\(50%\)/.test(css.clipPath);
      // Compare element identities even when two controls share a label.
      window.__auditFocused ??= new Map();
      if (!window.__auditFocused.has(el)) window.__auditFocused.set(el, window.__auditFocused.size);
      return { id: window.__auditFocused.get(el), visible, label: el.outerHTML.slice(0, 180) };
    });
    if (!item) {
      if (seen.size) return;
      continue;
    }
    if (!item.visible) throw new Error(`Invisible focus on ${item.label}`);
    if (seen.has(item.id)) {
      if (item.id === 0) return;
      throw new Error(`Tab cycle at ${item.label}`);
    }
    seen.add(item.id);
  }
  throw new Error('Could not complete a tab cycle');
}

async function partSentences() {
  const sentences = new Set();
  let modelCount = 0;
  for await (const filename of filesBelow('dist')) {
    if (path.basename(filename) !== 'models.json') continue;
    const manifest = JSON.parse(await readFile(filename, 'utf8'));
    const models = Array.isArray(manifest) ? manifest : manifest.models;
    if (!Array.isArray(models) || !models.length) throw new Error(`Empty model list in ${filename}`);
    for (const model of models) {
      modelCount++;
      if (!model.parts?.length) throw new Error(`Missing parts for ${model.id}`);
      for (const part of model.parts) {
        if (typeof part.sentence !== 'string' || !part.sentence.trim()) throw new Error(`Missing sentence for ${model.id}/${part.id}`);
        sentences.add(part.sentence.trim());
      }
    }
  }
  if (!modelCount) throw new Error('No model manifest found in dist');
  return [...sentences];
}

async function withoutScripts(page, origin) {
  const expected = await partSentences();
  await open(page, origin, '/');
  // Native disclosure controls remain available to a reader without scripts.
  for (const summary of await page.locator('details:not([open]) > summary').all()) {
    if (await summary.isVisible()) await summary.click();
  }
  const missing = await page.evaluate(sentences => {
    const normalize = text => text.normalize('NFC').replace(/\s+/gu, ' ').trim();
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    const fragments = [];
    while (walker.nextNode()) {
      const node = walker.currentNode;
      const el = node.parentElement;
      if (!el || el.closest('script, style, template') || !node.textContent.trim()) continue;
      const owner = el.closest('details:not([open])');
      if (owner && !owner.querySelector(':scope > summary')?.contains(el)) continue;
      const range = document.createRange();
      range.selectNodeContents(node);
      const rect = range.getBoundingClientRect();
      if (!rect.width || !rect.height || rect.right <= 0 || rect.left >= innerWidth) continue;
      let hidden = false;
      for (let ancestor = el; ancestor; ancestor = ancestor.parentElement) {
        const css = getComputedStyle(ancestor);
        if (css.display === 'none' || css.visibility !== 'visible' || Number(css.opacity) === 0 ||
            css.clipPath === 'inset(50%)' || css.contentVisibility === 'hidden') {
          hidden = true;
          break;
        }
        if (/(hidden|clip)/.test(css.overflowY)) {
          const clip = ancestor.getBoundingClientRect();
          if (rect.bottom <= clip.top || rect.top >= clip.bottom) { hidden = true; break; }
        }
      }
      if (!hidden) fragments.push(node.textContent);
    }
    const compact = normalize(fragments.join(''));
    const spaced = normalize(fragments.join(' '));
    return sentences.filter(value => !compact.includes(normalize(value)) && !spaced.includes(normalize(value)));
  }, expected);
  if (missing.length) throw new Error(`Missing visible part text: ${missing.join(' | ')}`);
  overview.push(['Visible part sentences', expected.length]);
}

async function reducedMotion(page, origin) {
  await open(page, origin, '/', '');
  await page.waitForFunction(() => document.documentElement.hasAttribute('data-still'), null, { timeout: 10_000 });
  const running = await page.evaluate(() => document.getAnimations().filter(animation => {
    const timing = animation.effect?.getComputedTiming();
    return animation.playState === 'running' && timing && timing.activeDuration > 100;
  }).length);
  if (running) throw new Error(`${running} animations still running`);
}

async function transfer(page, origin) {
  const cdp = await page.context().newCDPSession(page);
  const active = new Map();
  const bytes = new Map();
  let changed = Date.now();
  function count(type, amount) {
    bytes.set(type, (bytes.get(type) ?? 0) + Math.max(0, amount ?? 0));
  }
  cdp.on('Network.requestWillBeSent', event => {
    if (event.redirectResponse) count(active.get(event.requestId) ?? 'Other', event.redirectResponse.encodedDataLength);
    if (/^https?:/.test(event.request.url)) active.set(event.requestId, event.type ?? 'Other');
    changed = Date.now();
  });
  cdp.on('Network.responseReceived', event => {
    if (active.has(event.requestId)) active.set(event.requestId, event.type ?? 'Other');
  });
  cdp.on('Network.loadingFinished', event => {
    if (active.has(event.requestId)) count(active.get(event.requestId), event.encodedDataLength);
    active.delete(event.requestId);
    changed = Date.now();
  });
  cdp.on('Network.loadingFailed', event => {
    active.delete(event.requestId);
    changed = Date.now();
  });
  await cdp.send('Network.enable');
  async function settle() {
    const start = Date.now();
    do {
      await page.waitForTimeout(200);
      if (!active.size && Date.now() - changed >= 1000) return;
    } while (Date.now() - start < 120_000);
    throw new Error('Network did not settle during transfer measurement');
  }
  const totals = () => ({ bytesByType: Object.fromEntries(bytes), totalBytes: [...bytes.values()].reduce((a, b) => a + b, 0) });
  await open(page, origin, '/', '?gl=software&tier=mid');
  await page.waitForFunction(() => document.documentElement.dataset.world === 'ready', null, { timeout: 120_000 });
  await settle();
  const firstLoad = totals();
  let reachedEnd = false;
  for (let step = 0; step < 2000; step++) {
    const moved = await page.evaluate(() => {
      const before = scrollY;
      scrollBy({ top: Math.floor(innerHeight * 0.75), behavior: 'instant' });
      return scrollY !== before;
    });
    await page.waitForTimeout(200);
    if (!moved) {
      reachedEnd = true;
      break;
    }
  }
  if (!reachedEnd) throw new Error('Journey never reached the footer');
  await settle();
  const fullJourney = totals();
  await save('transfer.json', { unit: 'bytes', tier: 'mid', device: 'desk', firstLoad, fullJourney });
  console.log(`Transfer ${firstLoad.totalBytes} bytes on load, ${fullJourney.totalBytes} bytes through footer`);
}

async function scores(origin, device, route) {
  const chrome = await chromeLauncher.launch({
    chromePath: chromium.executablePath(),
    chromeFlags: ['--headless', '--disable-dev-shm-usage', ...softwareFlags, ...(process.getuid?.() === 0 ? ['--no-sandbox'] : [])],
    logLevel: 'silent',
  });
  try {
    const options = {
      port: chrome.port, output: 'json', logLevel: 'error',
      onlyCategories: ['performance', 'accessibility', 'best-practices', 'seo'],
    };
    const result = await lighthouse(`${origin}${route}`, options, device === 'desk' ? desktopConfig : undefined);
    if (!result) throw new Error('Lighthouse returned no result');
    const { lhr } = result;
    const name = `lighthouse-${slug(route)}-${device}`;
    await save(`${name}.json`, lhr);
    if (lhr.runtimeError) throw new Error(lhr.runtimeError.message);
    const scores = Object.fromEntries(Object.entries(lhr.categories).map(([id, category]) => [
      id, category.score === null ? null : Math.round(category.score * 100),
    ]));
    overview.push([name, scores]);
    console.log(`${name} ${Object.entries(scores).map(([id, score]) => `${id} ${score}`).join(', ')}`);
  } finally {
    await chrome.kill();
  }
}

await mkdir(reports, { recursive: true });
const server = await serve('dist');
let browser;
try {
  browser = await chromium.launch({ args: softwareFlags });
  await accessibility(browser, server.origin);
  await layout(browser, server.origin);
  for (const device of ['desk', 'phone']) {
    await check(`tab order ${device}`, () => withPage(browser, deviceOptions(device), async page => {
      await open(page, server.origin, '/');
      await focusWalk(page);
    }));
  }
  await check('No JavaScript', () => withPage(browser, { javaScriptEnabled: false }, page => withoutScripts(page, server.origin)));
  await check('Reduced motion', () => withPage(browser, { reducedMotion: 'reduce' }, page => reducedMotion(page, server.origin)));
  await check('Transfer', () => withPage(browser, deviceOptions('desk'), page => transfer(page, server.origin)));
  await browser.close();
  browser = undefined;
  for (const device of ['phone', 'desk']) {
    for (const route of ['/', '/paper/']) await check(`Lighthouse ${device} ${route}`, () => scores(server.origin, device, route));
  }
  await save('summary.json', { checks: overview, failures: errors });
  console.log(`Audit finished with ${errors.length} failed checks. See reports/summary.json`);
  if (errors.length) process.exitCode = 1;
} finally {
  try { await browser?.close(); } finally { await server.close(); }
}
