import { rename, rm, writeFile } from 'node:fs/promises';
import { chromium } from 'playwright';
import { PDFDocument } from 'pdf-lib';
import { serve } from './serve.mjs';

const output = 'dist/paper/nepali-dress-paper.pdf';
const temporary = `${output}.${process.pid}.tmp`;
const server = await serve('dist');
let browser;
try {
  browser = await chromium.launch();
  const page = await browser.newPage({ colorScheme: 'light', viewport: { width: 794, height: 1123 } });
  await page.emulateMedia({ media: 'print', colorScheme: 'light' });
  const response = await page.goto(`${server.origin}/paper/`);
  if (!response?.ok()) throw new Error('Could not load /paper/');
  await page.evaluate(async () => {
    document.documentElement.dataset.theme = 'light';
    for (const img of document.images) img.loading = 'eager';
    await Promise.all([document.fonts.ready, ...Array.from(document.images, img => img.decode())]);
  });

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
  await writeFile(temporary, await pdf.save());
  await rename(temporary, output);
  console.log(`${output} (${count} pages)`);
} finally {
  try {
    await browser?.close();
  } finally {
    await server.close();
    await rm(temporary, { force: true });
  }
}
