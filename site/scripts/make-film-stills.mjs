// Pictures of the finished 3D dresses with a transparent ground, for the film on devices without a graphics card.
// Each one is drawn on black and on white. The difference between the two gives the transparency.
// use: npm run build && node scripts/make-film-stills.mjs && npm run build
import { mkdir, readFile } from 'node:fs/promises';
import { chromium } from 'playwright';
import sharp from 'sharp';
import { serve } from './serve.mjs';

const { note, ...dresses } = JSON.parse(await readFile('src/data/film-stills.json', 'utf8'));
const out = 'src/assets/film/stills', SECOND = { 'haku-patasi': 9.6, 'gunyu-cholo': 22.7, bakkhu: 34.5 };
await mkdir(out, { recursive: true });
const server = await serve('dist');
const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const size = 1400;
let total = 0;
await Promise.all(Object.entries(dresses).map(async ([id, stills], i) => {
  const page = await (await browser.newContext({ viewport: { width: size, height: size }, bypassCSP: true })).newPage();
  await page.goto(`${server.origin}/?film=${SECOND[id]}&gl=software&tier=high`);
  await page.waitForFunction((part) => window.__film && window.__world?.has(part), 1 << i, { timeout: 300_000 });
  await page.evaluate((s) => window.__film.seek(s), SECOND[id]);
  await page.evaluate(async (dress) => {
    const w = window.__world;
    w.adapt = () => {};
    await w.exchange(dress, false);
    w.dpr = 1; w.resize(); w.stop(); w.wake = () => {};
    w.backdrop.render = w.backdrop.renderSmall = () => {};
    for (const o of [w.contact, w.flurry.object, w.strands.object, w.shadowCatcher, ...w.slots.values().map((s) => s.cloud?.object)]) o?.traverse((x) => x.layers.disableAll());
  }, id);
  for (const { id: name, box, px } of stills) {
    const [black, white] = await page.evaluate(([n, [left, bottom, width, height], px, size]) => {
      const w = window.__world, make = w.constructor.prototype.filmShot, ground = (window.__ground ??= w.renderer.setClearColor);
      w.filmShot = (f, s) => {
        make.call(w, f, s);
        // One camera for all pictures, moved only on the screen. So a detail lies exactly on the whole figure.
        s.fx = 0; s.fy = 0.83; s.pitch = 0.02; s.dx = -(left + width / 2) * px; s.dy = (bottom + height / 2 - 0.83) * px; s.props = s.shadow = s.strands = 0; s.light = 1.02;
        s.dist = 5.2;
        s.figures.forEach((a, k) => { a.mesh = k === n ? 1 : 0; a.cloud = 0; a.yaw = 0; });
      };
      w.showing = true;
      const zoom = (px * 2 * Math.tan((14 * Math.PI) / 180) * 5.2) / size;
      w.camera.zoom = zoom;
      return ['#000000', '#ffffff'].map((color) => {
        w.renderer.setClearColor = () => ground.call(w.renderer, color, 1);
        w.pointer.set(0, 0); w.pointerTo.set(0, 0);
        w.snapshot(); w.snapshot();
        return w.renderer.domElement.toDataURL('image/png');
      });
    }, [i, box, px, size]);
    const raw = async (url) => sharp(Buffer.from(url.split(',')[1], 'base64')).removeAlpha().raw().toBuffer();
    const [a, b] = await Promise.all([raw(black), raw(white)]), rgba = Buffer.alloc(size * size * 4);
    for (let p = 0; p < size * size; p++) {
      const alpha = 255 - Math.max(0, Math.round((b[p * 3] - a[p * 3] + b[p * 3 + 1] - a[p * 3 + 1] + b[p * 3 + 2] - a[p * 3 + 2]) / 3));
      for (let c = 0; c < 3; c++) rgba[p * 4 + c] = alpha > 4 ? Math.min(255, Math.round((a[p * 3 + c] * 255) / alpha)) : 0;
      rgba[p * 4 + 3] = alpha > 4 ? alpha : 0;
    }
    const width = Math.round(box[2] * px), height = Math.round(box[3] * px);
    const info = await sharp(rgba, { raw: { width: size, height: size, channels: 4 } })
      .extract({ left: Math.round((size - width) / 2), top: Math.round((size - height) / 2), width, height })
      .webp({ quality: 82, alphaQuality: 84, effort: 6 }).toFile(`${out}/${id}-${name}.webp`);
    total += info.size;
    console.log(id, name, width, height, info.size);
  }
}));
console.log('together', total);
await browser.close();
await server.close();
