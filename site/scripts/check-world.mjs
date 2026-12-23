// What does a visitor see when a file of the 3D view does not come, comes late, or when the graphics card gives up?
// use: npm run build && node scripts/check-world.mjs [name of one case]   (software WebGL, about 10 minutes)
// The cases with "film" in their name open the page on the film. The others open it on the path.
import { chromium } from 'playwright';
import { serve } from './serve.mjs';

const only = process.argv[2];
const server = await serve(process.env.DIST ?? 'dist');
const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
let failed = 0;

/** What the page shows now. */
const state = (page) => page.evaluate(() => {
  const act = (id) => document.querySelector(`[data-act="${id}"]`);
  const visible = (el) => !!el && getComputedStyle(el).visibility !== 'hidden' && getComputedStyle(el).display !== 'none';
  const stage = (id) => {
    const el = document.querySelector(`.stage[data-dress="${id}"]`);
    return {
      ready: el.hasAttribute('data-ready'),
      chip: !el.querySelector('.stage-chips button').disabled,
      replay: !el.querySelector('[data-action="replay"]')?.disabled,
      list: visible(el.querySelector('.stage-transcript')),
    };
  };
  const world = window.__world, text = document.querySelector('[data-opening-text]');
  return {
    world: document.documentElement.dataset.world, flat: 'flat' in document.documentElement.dataset, canvas: !!document.querySelector('#world canvas'), global: !!world,
    posters: Object.fromEntries(['opening', 'haku', 'gunyu'].map((id) => [id, visible(act(id).querySelector('.poster'))])),
    haku: stage('haku-patasi'), gunyu: stage('gunyu-cholo'),
    former: visible(document.querySelector('[data-former]')) && !document.querySelector('[data-former]').hidden,
    text: { inert: text.inert, out: text.style.getPropertyValue('--text-out') },
    reveal: world?.dress('haku-patasi')?.object.visible,
  };
});

const go = (page, id, q = 0.1) => page.evaluate(([id, q]) => {
  const el = document.querySelector(`[data-act="${id}"]`);
  scrollTo({ top: el.getBoundingClientRect().top + scrollY + q * (el.offsetHeight - innerHeight), behavior: 'instant' });
}, [id, q]);
const until = (page, test, arg, timeout = 60_000) => page.waitForFunction(test, arg, { timeout });
const lose = (page) => page.evaluate(() => { window.__gl.getExtension('WEBGL_lose_context').loseContext(); });
const isReady = () => document.documentElement.dataset.world === 'ready';
const isFlat = () => 'flat' in document.documentElement.dataset;
const stageReady = (id) => document.querySelector(`.stage[data-dress="${id}"]`).hasAttribute('data-ready');
const drawn = (id) => document.querySelector(`[data-act="${id}"]`).hasAttribute('data-drawn');

async function run(name, prepare, steps, { query = '', hash = '#start', ...options } = {}) {
  if (only && only !== name && !(only === 'film' && name.startsWith('film'))) return;
  const context = await browser.newContext({ viewport: { width: 640, height: 480 }, ...options });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  // A blocked file is an error line of the browser itself. All other error lines count.
  page.on('console', (m) => { if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) errors.push(m.text()); });
  await page.addInitScript(() => {
    const get = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (type, ...rest) {
      const gl = get.call(this, type, ...rest);
      if (type === 'webgl2') window.__gl = gl;
      return gl;
    };
    window.__frames = 0;
    const raf = requestAnimationFrame;
    window.requestAnimationFrame = (f) => { window.__frames++; return raf(f); };
  });
  const problems = [];
  const expect = (what, ok) => { if (!ok) problems.push(what); };
  const started = Date.now();
  try {
    await prepare(page);
    await page.goto(`${server.origin}/?gl=software&tier=low&debug${query}${hash}`);
    await steps(page, expect);
  } catch (e) {
    problems.push(e.message.split('\n')[0]);
  }
  for (const e of errors) problems.push(`error in the page: ${e}`);
  if (problems.length) { failed++; problems.push(JSON.stringify(await state(page).catch(() => null))); }
  console.log(`${problems.length ? 'FAILED' : 'ok'}  ${name}  ${((Date.now() - started) / 1000).toFixed(0)} s${problems.map((p) => `\n        ${p}`).join('')}`);
  await context.close();
}

/** After the end of the 3D view: posters, lists, text, no loop and no late work. */
async function expectFlat(page, expect) {
  await until(page, isFlat);
  await page.waitForTimeout(400);
  const s = await state(page);
  expect('the canvas is gone', !s.canvas && !s.global && s.world === undefined);
  expect('all posters show', Object.values(s.posters).every(Boolean));
  expect('the lists of parts show', s.haku.list && s.gunyu.list && !s.haku.ready);
  expect('the slider of the points is hidden', !s.former);
  await go(page, 'gunyu', 0.5);
  await page.waitForTimeout(500);
  await go(page, 'opening', 0);
  await page.setViewportSize({ width: 700, height: 500 });
  await page.waitForTimeout(500);
  await go(page, 'opening', 0);
  await page.waitForTimeout(500);
  const before = await page.evaluate(() => window.__frames);
  await page.waitForTimeout(4000);
  const after = await state(page);
  expect(`no animation loop (${await page.evaluate((n) => window.__frames - n, before)} frames)`, await page.evaluate((n) => window.__frames - n < 5, before));
  expect('the title is back at the top', !after.text.inert && after.text.out === '');
  expect('nothing came back', after.world === undefined && !after.canvas && !after.haku.ready && after.posters.opening);
  expect('a link of the opening gets the focus', await page.evaluate(() => { const a = document.querySelector('[data-opening-text] a'); a.focus(); return document.activeElement === a; }));
}

const nothing = async () => {};
const block = (pattern) => (page) => page.route(pattern, (route) => route.abort());
const slow = (pattern, ms) => (page) => page.route(pattern, async (route) => { await new Promise((r) => setTimeout(r, ms)); await route.continue().catch(() => {}); });
const never = (pattern) => (page) => page.route(pattern, () => {});

await run('all files come', nothing, async (page, expect) => {
  await until(page, isReady);
  await until(page, stageReady, 'haku-patasi');
  await until(page, () => !document.querySelector('[data-former]').hidden);
  await go(page, 'haku');
  await until(page, drawn, 'haku');
  await page.waitForTimeout(2000);
  const s = await state(page);
  expect('the dress shows and its poster is gone', s.reveal && !s.posters.haku && s.haku.chip && s.haku.replay);
  await go(page, 'gunyu', 0.5);
  await until(page, stageReady, 'gunyu-cholo');
});

await run('no model', block(/haku-patasi-lite\.[^/]*\.glb/), async (page, expect) => {
  await until(page, isReady);
  await go(page, 'haku');
  await page.waitForTimeout(3000);
  const s = await state(page);
  expect('the poster of Haku Patasi stays', s.posters.haku && !s.haku.ready && s.haku.list);
  await page.unroute(/haku-patasi-lite\.[^/]*\.glb/);
  await until(page, stageReady, 'haku-patasi');
  await until(page, drawn, 'haku');
});

await run('no points', block(/haku-patasi-path-lite\.[^/]*\.bin/), async (page, expect) => {
  await until(page, isReady);
  await until(page, stageReady, 'haku-patasi');
  await go(page, 'opening', 0.55);
  await page.waitForTimeout(1500);
  let s = await state(page);
  expect('the finished dress shows in the opening', s.reveal);
  expect('the slider of the points is hidden', !s.former);
  await go(page, 'haku');
  await until(page, drawn, 'haku');
  await page.waitForTimeout(800);
  s = await state(page);
  expect('the controls work', s.haku.chip && !s.haku.replay && !s.posters.haku && s.reveal);
  await page.unroute(/haku-patasi-path-lite\.[^/]*\.bin/);
  await until(page, () => !document.querySelector('.stage[data-dress="haku-patasi"] [data-action="replay"]').disabled);
});

await run('points with an error page', (page) => page.route(/haku-patasi-path-lite\.[^/]*\.bin/, (route) => route.fulfill({ status: 503, body: 'busy' })), async (page, expect) => {
  await until(page, isReady);
  await until(page, stageReady, 'haku-patasi');
  await go(page, 'haku');
  await until(page, drawn, 'haku');
  await page.waitForTimeout(800);
  expect('the dress shows', (await state(page)).reveal);
});

await run('points never end', never(/haku-patasi-path-lite\.[^/]*\.bin/), async (page, expect) => {
  await until(page, isReady);
  await until(page, stageReady, 'haku-patasi');
  await go(page, 'haku');
  await until(page, drawn, 'haku');
  await page.waitForTimeout(800);
  expect('the dress shows', (await state(page)).reveal);
  await go(page, 'gunyu', 0.5);
  await until(page, stageReady, 'gunyu-cholo');
});

await run('points come late', slow(/haku-patasi-path-lite\.[^/]*\.bin/, 9000), async (page, expect) => {
  await until(page, isReady);
  await until(page, stageReady, 'haku-patasi');
  await go(page, 'opening', 0.55);
  await page.waitForTimeout(800);
  expect('the finished dress shows until then', (await state(page)).reveal);
  await until(page, () => !document.querySelector('[data-former]').hidden);
  await page.waitForTimeout(800);
  expect('the dress does not disappear when the points come', (await state(page)).reveal);
  await go(page, 'haku');
  await page.waitForTimeout(800);
  await go(page, 'opening', 0.4);
  await page.waitForTimeout(1200);
  expect('the points form the dress again on the way back', !(await state(page)).reveal);
});

await run('no first painting', block(/courtyard-m\.[^/]*\.webp/), expectFlat);
await run('no later painting', block(/terraces-m\.[^/]*\.webp/), async (page, expect) => {
  await until(page, isReady);
  await until(page, stageReady, 'haku-patasi');
  await go(page, 'gunyu', 0.5);
  await page.waitForTimeout(4000);
  const s = await state(page);
  expect('the poster of Gunyu Cholo stays', s.posters.gunyu && !s.gunyu.ready);
  expect('Haku Patasi still works', s.haku.ready && s.world === 'ready');
});
await run('all files are slow', slow(/_astro\/.*\.(glb|bin|webp)/, 5000), async (page, expect) => {
  await page.waitForTimeout(2500);
  expect('the poster shows while the first painting loads', (await state(page)).posters.opening);
  await until(page, isReady);
  await go(page, 'haku');
  await page.waitForTimeout(500);
  expect('the poster shows while the model loads', (await state(page)).posters.haku);
  await until(page, drawn, 'haku');
});

await run('context lost before the first painting', slow(/courtyard-m\.[^/]*\.webp/, 4000), async (page, expect) => {
  await until(page, () => document.documentElement.dataset.world === 'loading');
  await lose(page);
  await expectFlat(page, expect);
});
await run('context lost while the model loads', slow(/haku-patasi-lite\.[^/]*\.glb/, 3000), async (page, expect) => {
  await until(page, isReady);
  await lose(page);
  await expectFlat(page, expect);
});
await run('context lost while the shaders compile', nothing, async (page, expect) => {
  await until(page, isReady);
  await until(page, () => window.__world?.compiling.size > 0 || window.__world?.dress('haku-patasi'));
  await lose(page);
  await expectFlat(page, expect);
});
await run('context lost after all is there', nothing, async (page, expect) => {
  await until(page, isReady);
  await until(page, stageReady, 'haku-patasi');
  await go(page, 'haku');
  await until(page, drawn, 'haku');
  await page.waitForTimeout(500);
  await page.evaluate(() => document.querySelector('.stage[data-dress="haku-patasi"] .stage-chips [data-part]').click());
  await lose(page);
  await expectFlat(page, expect);
});

// ---------- the film
const filmState = (page) => page.evaluate(() => {
  const root = document.querySelector('[data-film]'), poster = root.querySelector('.film-poster');
  return {
    state: root.dataset.state, live: root.hasAttribute('data-live'), poster: getComputedStyle(poster).visibility !== 'hidden', time: window.__film?.time,
    action: root.querySelector('[data-film-toggle]').dataset.action, title: getComputedStyle(root.querySelector('h1')).display !== 'none',
    lite: root.querySelectorAll('[data-film-stage] canvas').length, saved: localStorage.getItem('dress-film'), stuck: getComputedStyle(root.querySelector('[data-film-toggle]')).display === 'none',
  };
});
const FILM = { query: '&film', hash: '' };
const playing = () => document.querySelector('[data-film]').dataset.state === 'playing';
const past = (s) => window.__film.time > s;
const press = (page) => page.evaluate(() => document.querySelector('[data-film-toggle]').click());

await run('film plays by itself, pause stays after a reload', nothing, async (page, expect) => {
  expect('the poster shows first', (await filmState(page)).poster);
  await until(page, playing);
  await until(page, past, 0.5);
  await press(page);
  let s = await filmState(page);
  expect('pause works and is saved', s.state === 'paused' && s.saved === 'paused' && s.action === 'play');
  // The dress that is on its way still comes. Then all must be quiet.
  let quiet = false;
  for (let i = 0; i < 8 && !quiet; i++) {
    const before = await page.evaluate(() => window.__frames);
    await page.waitForTimeout(2000);
    quiet = await page.evaluate((n) => window.__frames - n < 5, before);
  }
  expect('a paused film draws nothing', quiet);
  expect('the time stands', (await filmState(page)).time === s.time);
  await page.reload();
  await until(page, isReady);
  await page.waitForTimeout(2500);
  s = await filmState(page);
  expect('it is still paused after a reload', s.state === 'paused' && s.time === 0);
  await press(page);
  await until(page, past, 0.3);
  expect('play forgets the pause', (await filmState(page)).saved === null);
}, FILM);
await run('film with reduced motion still plays, the pause for the whole page stops it', nothing, async (page, expect) => {
  await until(page, playing);
  await until(page, past, 0.3);
  await page.evaluate(() => { localStorage.setItem('dress-still', '1'); dispatchEvent(new Event('dress:still')); });
  await page.waitForTimeout(300);
  expect('it pauses with the page', (await filmState(page)).state === 'paused');
}, { ...FILM, reducedMotion: 'reduce' });
await run('film keys and slider', nothing, async (page, expect) => {
  await until(page, playing);
  await page.focus('#film');
  await page.keyboard.press('Space');
  expect('space pauses', (await filmState(page)).state === 'paused' && await page.evaluate(() => scrollY === 0));
  await page.focus('[data-film-range]');
  await page.keyboard.press('End');
  await until(page, past, 53);
  await page.keyboard.press('Home');
  await until(page, () => window.__film.time < 0.2);
  expect('the slider says the time in words', /seconds/.test(await page.getAttribute('[data-film-range]', 'aria-valuetext')));
}, FILM);
await run('film goes to a second whose files are not there yet', slow(/bakkhu-lite\.[^/]*\.glb/, 5000), async (page, expect) => {
  await until(page, playing);
  await page.evaluate(() => { window.__done = false; window.__film.seek(34).then(() => { window.__done = true; }); });
  await page.waitForTimeout(1500);
  const s = await filmState(page);
  expect('it waits with a picture and without a hole', !(await page.evaluate(() => window.__done)) && s.live && s.time < 30);
  await until(page, () => window.__done);
  expect('it arrives', Math.abs((await filmState(page)).time - 34) < 0.1 && await page.evaluate(() => window.__world.dress('bakkhu').object.visible));
}, FILM);
await run('film waits for a late second dress', slow(/gunyu-cholo-lite\.[^/]*\.glb/, 9000), async (page, expect) => {
  await until(page, () => window.__film && window.__world?.has(1));
  await page.evaluate(() => { const r = document.querySelector('[data-film-range]'); r.value = '13.6'; r.dispatchEvent(new Event('input')); });
  await until(page, () => document.querySelector('[data-film]').dataset.state === 'waiting' && window.__film.time > 13);
  const t = (await filmState(page)).time, before = await page.evaluate(() => window.__world.time);
  await page.waitForTimeout(1500);
  expect('the film stands before the band', t <= 14.35 && (await filmState(page)).time <= 14.35);
  expect('the threads still move', await page.evaluate((b) => window.__world.time > b, before));
  await until(page, past, 16.5);
}, FILM);
await run('film goes around a dress that never comes', block(/gunyu-cholo-lite\.[^/]*\.glb/), async (page, expect) => {
  await until(page, () => window.__film && window.__world?.has(1) && window.__world.has(4), null, 90_000);
  await page.evaluate(() => { const r = document.querySelector('[data-film-range]'); r.value = '13.6'; r.dispatchEvent(new Event('input')); });
  await until(page, past, 27, 90_000);
  expect('the next chapter plays', (await filmState(page)).time < 34);
}, FILM);
await run('film loses the graphics card and goes on', nothing, async (page, expect) => {
  await until(page, playing);
  await until(page, past, 0.4);
  const t = (await filmState(page)).time;
  await lose(page);
  await until(page, isFlat);
  await until(page, () => document.querySelectorAll('[data-film-stage] canvas').length === 2 && document.querySelector('[data-film]').hasAttribute('data-live'));
  await until(page, past, t + 0.3);
  expect('the path shows its posters', (await state(page)).posters.haku);
}, FILM);
await run('film without a graphics card', nothing, async (page, expect) => {
  await until(page, playing);
  await until(page, past, 0.5);
  const s = await filmState(page);
  expect('the light film plays', s.live && s.lite === 2);
  await page.evaluate(() => window.__film.seek(43));
  await go(page, 'haku');
  await page.waitForTimeout(800);
  expect('the path shows its posters and lists', (await state(page)).posters.haku && (await state(page)).haku.list);
}, { query: '&film=lite', hash: '' });
await run('film has no picture at all', block(/_astro\/courtyard[^/]*\.webp/), async (page, expect) => {
  await until(page, () => document.querySelector('[data-film]').dataset.state === 'failed', null, 90_000);
  const s = await filmState(page);
  expect('poster and title stay, the player goes', s.poster && s.title && s.stuck);
}, FILM);
await run('film with Save-Data waits for Play', (page) => page.addInitScript(() => { Object.defineProperty(navigator, 'connection', { value: { saveData: true } }); }), async (page, expect) => {
  const files = [];
  page.on('request', (r) => { if (/\.(glb|bin)|world\./.test(r.url())) files.push(r.url()); });
  await page.waitForTimeout(4000);
  const s = await filmState(page);
  expect('only the poster and a Play button', s.state === 'closed' && s.action === 'play' && s.poster && !files.length);
  await press(page);
  await until(page, playing);
}, FILM);
await run('film hands over to the path and takes back', nothing, async (page, expect) => {
  await until(page, playing);
  await page.evaluate(() => scrollTo({ top: innerHeight * 0.5, behavior: 'instant' }));
  await page.waitForTimeout(1200);
  await go(page, 'opening', 0.2);
  await page.waitForTimeout(1200);
  const t = (await filmState(page)).time;
  await page.waitForTimeout(1200);
  expect('the film rests while the path is on the screen', (await filmState(page)).time === t);
  await go(page, 'haku');
  await until(page, drawn, 'haku');
  await page.evaluate(() => scrollTo({ top: 0, behavior: 'instant' }));
  await until(page, past, t + 0.3);
}, FILM);

await browser.close();
await server.close();
console.log(failed ? `${failed} cases failed` : 'All cases passed');
process.exitCode = failed ? 1 : 0;
