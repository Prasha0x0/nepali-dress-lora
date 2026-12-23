import assert from 'node:assert/strict';
import { rename, rm, writeFile } from 'node:fs/promises';
import { chromium } from 'playwright';
import { PDFDocument } from 'pdf-lib';
import { serve } from './serve.mjs';

async function publish(output, pdf) {
  const temporary = `${output}.${process.pid}.tmp`;
  try {
    await writeFile(temporary, await pdf.save());
    await rename(temporary, output);
  } finally {
    await rm(temporary, { force: true });
  }
  console.log(`${output} (${pdf.getPageCount()} pages)`);
}

async function loadPrintPage(page, origin, section) {
  await page.emulateMedia({ media: 'print', colorScheme: 'light' });
  const response = await page.goto(`${origin}/${section}/`);
  if (!response?.ok()) throw new Error(`Could not load /${section}/`);
  await page.evaluate(async () => {
    document.documentElement.dataset.theme = 'light';
    for (const img of document.images) img.loading = 'eager';
    await Promise.all([document.fonts.ready, ...Array.from(document.images, img => img.decode())]);
  });
}

async function paper(browser, origin) {
  const page = await browser.newPage({ colorScheme: 'light', viewport: { width: 794, height: 1123 } });
  await loadPrintPage(page, origin, 'paper');

  // Measure in CSS pixels at the printable width. Chromium uses 96 CSS px/in.
  const margins = await page.evaluate(() => {
    const probe = document.createElement('div');
    probe.style.setProperty('position', 'absolute');
    probe.style.setProperty('width', '210mm');
    probe.style.setProperty('visibility', 'hidden');
    document.body.append(probe);
    const measure = document.createElement('div');
    probe.append(measure);
    const sides = new Map();
    function visit(rules) {
      for (const rule of rules) {
        if (rule instanceof CSSPageRule) {
          const selector = rule.selectorText || '';
          const side = sides.get(selector) ?? {};
          for (const key of ['margin-left', 'margin-right']) {
            const value = rule.style.getPropertyValue(key);
            if (!value) continue;
            measure.style.setProperty('width', value);
            side[key] = measure.getBoundingClientRect().width;
          }
          sides.set(selector, side);
        } else if (rule instanceof CSSMediaRule && !matchMedia(rule.conditionText).matches) {
          continue;
        } else if (rule.cssRules) visit(rule.cssRules);
      }
    }
    for (const sheet of document.styleSheets) {
      if (!sheet.disabled && (!sheet.media.mediaText || matchMedia(sheet.media.mediaText).matches)) visit(sheet.cssRules);
    }
    probe.remove();
    const general = sides.get('') ?? {};
    return Math.max(0, ...Array.from(sides.values(), side =>
      (side['margin-left'] ?? general['margin-left'] ?? 0) +
      (side['margin-right'] ?? general['margin-right'] ?? 0)));
  });
  const width = Math.floor(210 * 96 / 25.4 - margins);
  await page.setViewportSize({ width, height: 1123 });
  const overflow = await page.evaluate(() => {
    const limit = document.documentElement.clientWidth;
    return Array.from(document.body.querySelectorAll('*')).filter(el => {
      if (!el.checkVisibility() || el.closest('svg') !== null && el.localName !== 'svg') return false;
      const rect = el.getBoundingClientRect();
      return rect.width > limit + 1 || (rect.width > 0 && (rect.left < -1 || rect.right > limit + 1));
    }).slice(0, 8).map(el => `${el.localName}${el.id ? '#' + el.id : ''}`);
  });
  if (overflow.length) throw new Error(`Print overflow at ${width}px: ${overflow.join(', ')}`);

  const pdf = await PDFDocument.load(await page.pdf({
    format: 'A4', preferCSSPageSize: true, printBackground: true, tagged: true, outline: true,
  }), { updateMetadata: false });
  const count = pdf.getPageCount();
  if (count < 5 || count > 24) throw new Error(`Expected 5 to 24 pages, got ${count}`);
  for (const sheet of pdf.getPages()) {
    const size = sheet.getSize();
    if (Math.abs(size.width - 595.28) > 2 || Math.abs(size.height - 841.89) > 2) {
      throw new Error(`Expected portrait A4, got ${size.width} x ${size.height} pt`);
    }
  }
  const title = (await page.title()).trim() || 'Nepali traditional dress';
  pdf.setTitle(title, { showInWindowTitleBar: true });
  pdf.setAuthor('Prashansa Tuladhar');
  pdf.setSubject('A student research project on diffusion models for Nepali traditional dress');
  pdf.setKeywords(['Nepali traditional dress', 'diffusion models', 'LoRA', 'Haku Patasi', 'Gunyu Cholo', 'Bakkhu']);
  pdf.setCreator('');
  pdf.setProducer('Prashansa Tuladhar');
  await publish('dist/paper/nepali-dress-paper.pdf', pdf);
  await page.close();
}

async function talk(browser, origin) {
  const page = await browser.newPage({
    javaScriptEnabled: false, colorScheme: 'light', viewport: { width: 1280, height: 720 },
  });
  await loadPrintPage(page, origin, 'talk');
  const slides = page.locator('[data-slide]');
  const count = await slides.count();
  assert.equal(count, 16, 'Incomplete slide deck');
  for (const slide of await slides.all()) {
    assert.ok(await slide.isVisible(), 'Hidden print slide');
    assert.ok((await slide.innerText()).trim(), 'Empty print slide');
  }
  // A PDF keeps a JPEG as it is, but it stores WebP pixels without compression loss: 17 MB instead of 3.
  await page.evaluate(async () => {
    for (const img of document.querySelectorAll('.talk img:not([src^="/cloth/"])')) {
      const canvas = document.createElement('canvas');
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      canvas.getContext('2d').drawImage(img, 0, 0);
      img.removeAttribute('srcset');
      img.src = canvas.toDataURL('image/jpeg', .86);
      await img.decode();
    }
  });
  await page.evaluate(canonical => {
    for (const link of document.querySelectorAll('a[href]')) {
      const url = new URL(link.href);
      if (url.origin === location.origin && !(url.pathname === location.pathname && url.hash)) {
        link.href = canonical + url.pathname + url.search + url.hash;
      }
    }
  }, 'https://dress.prashansa.com.np');
  const pdf = await PDFDocument.load(await page.pdf({
    width: '1280px', height: '720px', preferCSSPageSize: true,
    printBackground: true, tagged: true, outline: true, displayHeaderFooter: false,
  }), { updateMetadata: false });
  assert.equal(pdf.getPageCount(), count, 'Talk PDF must have one page per slide');
  for (const sheet of pdf.getPages()) {
    const { width, height } = sheet.getSize();
    assert.ok(Math.abs(width - height * 16 / 9) < 2, `Unexpected talk page size ${width} x ${height} pt`);
  }
  pdf.setTitle((await page.title()).trim(), { showInWindowTitleBar: true });
  pdf.setAuthor('Prashansa Tuladhar');
  pdf.setCreator('Prashansa Tuladhar');
  await publish('dist/talk/nepali-dress-talk.pdf', pdf);
  await page.close();
}

const server = await serve('dist');
let browser;
try {
  browser = await chromium.launch();
  await paper(browser, server.origin);
  await talk(browser, server.origin);
} finally {
  try { await browser?.close(); } finally { await server.close(); }
}
