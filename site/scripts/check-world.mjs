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

async function expectQuiet(page, expect, what) {
  // A file that is on its way may still come and show itself. After that, nothing may run.
  for (let i = 0; i < 6; i++) {
    const before = await page.evaluate(() => window.__frames);
    await page.waitForTimeout(2500);
    if (await page.evaluate((n) => window.__frames - n < 5, before)) return;
  }
  expect(what, false);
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
  await expectQuiet(page, expect, 'no animation loop');
  const after = await state(page);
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
  await until(page, () => getComputedStyle(document.querySelector('[data-act="haku"] .poster')).visibility === 'hidden');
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
  await expectQuiet(page, expect, 'a paused film draws nothing');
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
  expect('the slider stands there too', await page.evaluate(() => document.querySelector('[data-film-range]').value === '34'));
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
  await page.focus('#film');
  await page.keyboard.press('k');
  const after = await filmState(page);
  expect('the keys of a failed film do nothing', after.state === 'failed' && after.saved === null);
  expect('a call for a second ends', await page.evaluate(() => window.__film.seek(5).then(() => false, () => true)));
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

const slide = (page, s) => page.evaluate((s) => { const r = document.querySelector('[data-film-range]'); r.value = String(s); r.dispatchEvent(new Event('input')); }, s);
/** How bright the middle of the light film is. An empty or lost picture is near 0. */
const light = (page) => page.evaluate(() => {
  // The canvas can belong to a worker, so its picture is copied first.
  const own = document.querySelector('[data-film-stage] canvas'), c = Object.assign(document.createElement('canvas'), { width: own.width, height: own.height });
  c.getContext('2d').drawImage(own, 0, 0);
  const d = c.getContext('2d').getImageData(0, c.height * 0.3, c.width, c.height * 0.4).data;
  let sum = 0;
  for (let i = 0; i < d.length; i += 4) sum += d[i] + d[i + 1] + d[i + 2];
  return sum / (d.length / 4) / 3;
});
for (const [query, name] of [['&film=25', 'film at a far second keeps the poster until its picture is there'], ['&film=25&gl=off', 'light film at a far second keeps the poster too']]) {
  await run(`film: ${name}`, slow(/terraces-m\.[^/]*\.webp/, 4000), async (page, expect) => {
    let early = false;
    for (let i = 0; i < 12; i++) {
      const s = await filmState(page);
      if (s.live && s.time < 24) early = true;
      if (!s.live && !s.poster) early = true;
      await page.waitForTimeout(250);
    }
    expect('no other picture and no empty picture before it', !early);
    await until(page, () => document.querySelector('[data-film]').hasAttribute('data-live') && window.__film.time === 25);
  }, { query, hash: '' });
}
await run('film paused at a far second survives a lost graphics card', nothing, async (page, expect) => {
  await until(page, playing);
  await page.evaluate(() => window.__film.seek(34));
  await page.evaluate(() => { window.__gl.getExtension('WEBGL_lose_context').loseContext(); });
  await until(page, isFlat);
  expect('the poster shows at once', (await filmState(page)).poster);
  await until(page, () => document.querySelector('[data-film]').hasAttribute('data-live'));
  const s = await filmState(page);
  expect('the same second comes back', s.time === 34 && s.lite === 2);
  expect('it has a picture', await light(page) > 40);
}, FILM);
await run('light film keeps its picture in a new window size', nothing, async (page, expect) => {
  await until(page, playing);
  await until(page, past, 0.3);
  for (const width of [700, 560, 640]) {
    await page.setViewportSize({ width, height: 480 });
    const dark = await page.evaluate(async () => {
      const c = document.querySelector('[data-film-stage] canvas'), g = Object.assign(document.createElement('canvas'), { width: 1, height: 1 }).getContext('2d', { willReadFrequently: true });
      for (let i = 0; i < 12; i++) { await new Promise((r) => requestAnimationFrame(r)); g.clearRect(0, 0, 1, 1); g.drawImage(c, c.width >> 1, c.height >> 1, 1, 1, 0, 0, 1, 1); const d = g.getImageData(0, 0, 1, 1).data; if (d[0] + d[1] + d[2] === 0) return true; }
      return false;
    });
    expect(`no empty frame at ${width}`, !dark);
  }
}, { query: '&film=lite', hash: '' });
await run('film gives up when no part of it comes', block(/\.glb|\/s_(haku|gunyu|bakkhu)_/), async (page, expect) => {
  await until(page, () => document.querySelector('[data-film]').dataset.state === 'failed', null, 120_000);
  expect('poster and note', (await filmState(page)).poster && await page.evaluate(() => !document.querySelector('[data-film-note]').hidden));
}, FILM);
await run('film answers each call for a second', nothing, async (page, expect) => {
  await until(page, playing);
  const [a, b] = await page.evaluate(async () => {
    const one = window.__film.seek(9).then(() => 'done', () => 'lost'), two = window.__film.seek(6).then(() => 'done', () => 'lost');
    return Promise.all([one, two]);
  });
  expect('the first call ends and the second one arrives', a === 'lost' && b === 'done' && (await filmState(page)).time === 6);
}, FILM);
await run('film stands while the visitor holds the slider', nothing, async (page, expect) => {
  await until(page, playing);
  await until(page, () => window.__world.has(1));
  await page.evaluate(() => document.querySelector('[data-film-range]').dispatchEvent(new PointerEvent('pointerdown', { bubbles: true })));
  await slide(page, 8);
  await page.waitForTimeout(1500);
  expect('the time stands', (await filmState(page)).time === 8);
  expect('the slider says this second', /^8 /.test(await page.getAttribute('[data-film-range]', 'aria-valuetext')));
  await page.evaluate(() => dispatchEvent(new PointerEvent('pointerup')));
  await until(page, past, 8.3);
}, FILM);
await run('film keeps the last button while it has the focus', nothing, async (page, expect) => {
  await until(page, playing);
  await page.evaluate(() => { for (const p of [1, 2, 4, 8, 16]) window.__world.want(p); });
  await until(page, () => [1, 2, 4, 8, 16].every((p) => window.__world.has(p)), null, 90_000);
  await slide(page, 52);
  await until(page, past, 52.05);
  await page.focus('.film-go');
  await page.waitForTimeout(2500);
  expect('the button stays', (await filmState(page)).time < 53 && await page.evaluate(() => document.activeElement?.className.includes('film-go') && getComputedStyle(document.activeElement).visibility === 'visible'));
  await page.evaluate(() => document.activeElement.blur());
  await until(page, () => window.__film.time < 10);
}, FILM);
await run('film shows only the two measured scores', nothing, async (page, expect) => {
  await until(page, playing);
  await page.evaluate(() => { window.__seen = new Set(); new MutationObserver(() => window.__seen.add(document.querySelector('[data-film-score]').textContent)).observe(document.querySelector('[data-film-score]'), { childList: true, characterData: true, subtree: true }); });
  await slide(page, 45.4);
  await until(page, past, 48.2);
  const seen = await page.evaluate(() => [...window.__seen]);
  const both = await page.evaluate(() => { const d = document.querySelector('[data-film-score]').dataset; return [d.from, d.to]; });
  expect(`only measured values (${seen})`, seen.length > 0 && seen.every((v) => both.includes(v)) && seen.at(-1) === both[1]);
}, { query: '&film=lite', hash: '' });
await run('film does not take the posters of the path away', nothing, async (page, expect) => {
  await until(page, playing);
  await until(page, () => window.__world.has(1));
  await page.waitForTimeout(800);
  expect('no part of the path counts as drawn', await page.evaluate(() => !document.querySelector('[data-act][data-drawn]')));
}, FILM);

await browser.close();
await server.close();
console.log(failed ? `${failed} cases failed` : 'All cases passed');
process.exitCode = failed ? 1 : 0;
