// Loads the 3D world after the page is idle, if the device can run it. Until then, and without it, the posters stay.
import type { World as WorldType } from '../scene/world';
import type { DressId, Tier } from '../scene/types';
import { mountFilm } from './film';
import type { Probe } from './gl-probe';

const root = document.documentElement;
const query = new URLSearchParams(location.search);
type Nav = Navigator & { connection?: { saveData?: boolean }; deviceMemory?: number };

const TIERS: Record<Tier['id'], Tier> = {
  high: { id: 'high', detail: 2, dpr: 2, shadows: true, lite: false, points: 26000, antialias: true, fps: 60 },
  mid: { id: 'mid', detail: 1, dpr: 1.5, shadows: true, lite: false, points: 20000, antialias: true, fps: 60 },
  low: { id: 'low', detail: 0, dpr: 1.25, shadows: false, lite: true, points: 9000, antialias: false, fps: 40 },
};

const ORDER = ['low', 'mid', 'high'] as const;
const forced = ORDER.find((id) => id === query.get('tier'));

/** The tier that this device needed before, in this session. */
function known(): Tier['id'] | undefined {
  try { return ORDER.find((id) => id === sessionStorage.getItem('dress-tier')); } catch { return undefined; }
}

const cores = navigator.hardwareConcurrency || 4, memory = (navigator as Nav).deviceMemory ?? 8;
const touch = matchMedia('(pointer: coarse)').matches;
/** A small device gets the low tier. This is known before the WebGL context exists. */
const small = memory <= 3 || cores <= 3 || (touch && (cores < 6 || memory < 6));

function startTier(gl: WebGL2RenderingContext): Tier {
  if (forced) return TIERS[forced];
  const tier = pickTier(gl), before = known();
  return before && ORDER.indexOf(before) < ORDER.indexOf(tier.id) ? TIERS[before] : tier;
}

function slower(tier: Tier): Tier | null {
  const next = ORDER[ORDER.indexOf(tier.id) - 1];
  if (forced || !next) return null;
  try { sessionStorage.setItem('dress-tier', next); } catch { /* The next page measures again. */ }
  root.dataset.tier = next;
  return { ...TIERS[next], lite: tier.lite || TIERS[next].lite };
}

function pickTier(gl: WebGL2RenderingContext): Tier {
  const info = gl.getExtension('WEBGL_debug_renderer_info');
  const gpu = info ? String(gl.getParameter(info.UNMASKED_RENDERER_WEBGL)) : '';
  if (small || gl.getParameter(gl.MAX_TEXTURE_SIZE) < 8192) return TIERS.low;
  if (touch) return { ...TIERS.mid, lite: true, points: 14000 };
  // A graphics unit inside the processor has little speed for each pixel. One canvas pixel for one CSS pixel looks right there.
  if (/Intel(?!.*Arc)|UHD|HD Graphics/i.test(gpu)) return { ...TIERS.mid, dpr: 1 };
  if (/Mali|Adreno [1-5]/i.test(gpu) || cores < 8) return TIERS.mid;
  return TIERS.high;
}

const idle = () => new Promise<void>((done) => {
  const go = () => ('requestIdleCallback' in window ? requestIdleCallback(() => done(), { timeout: 2500 }) : setTimeout(done, 1200));
  if (document.readyState === 'complete') go(); else addEventListener('load', go, { once: true });
});

/** No 3D view: the page shows its pictures and the full lists of parts. */
function flat(): void {
  delete root.dataset.world;
  root.dataset.flat = '';
}

let stop: (() => void) | undefined;
const filmRoot = document.querySelector<HTMLElement>('[data-film]');
const film = filmRoot ? mountFilm(filmRoot) : undefined;

/** The film without a graphics card: a small picture that the processor draws. */
async function liteFilm(): Promise<void> {
  const slot = document.querySelector<HTMLElement>('[data-film-stage]');
  if (!film || !slot) return;
  try {
    const { startLite } = await import('../scene/film-lite');
    await startLite(slot, film);
  } catch (e) {
    film.fail();
    if (import.meta.env.DEV || query.has('debug')) console.warn(e);
  }
}

/** Some browsers give a software renderer without a word. It is much too slow for the world. */
const SOFTWARE = /swiftshader|llvmpipe|softpipe|basic render|software rasterizer/i;

/** Is there a usable graphics card? A worker finds out, because the question alone can stop the page for half a second. */
async function probe(attributes: WebGLContextAttributes): Promise<Probe['gl']> {
  if (!('OffscreenCanvas' in window) || !('Worker' in window)) return 'unknown';
  // Who has had the 3D view before does not wait for the question. If the card is gone, the page finds out by itself.
  try { if (localStorage.getItem('dress-gl') === 'yes') return 'yes'; } catch { /* Ask again. */ }
  let worker: Worker | undefined;
  try {
    return await new Promise<Probe['gl']>((done) => {
      worker = new Worker(new URL('./gl-probe.ts', import.meta.url), { type: 'module' });
      worker.onmessage = ({ data }: MessageEvent<Probe>) => done(data.gl);
      worker.onerror = () => done('unknown');
      setTimeout(done, 4000, 'unknown');
      worker.postMessage(attributes);
    });
  } catch { return 'unknown'; } finally { worker?.terminate(); }
}

async function start(asked = false): Promise<void> {
  const host = document.getElementById('world');
  const saving = !!(navigator as Nav).connection?.saveData;
  if (saving && !asked) {
    flat();
    film?.gate(() => { void start(true).catch(broken); });
    return;
  }
  if (!host || query.get('gl') === 'off' || query.get('film') === 'lite') { flat(); await idle(); return liteFilm(); }
  const canvas = document.createElement('canvas');
  const software = query.get('gl') === 'software';
  // Smooth edges must be asked for before the context exists. The low tier does without them.
  const antialias = !saving && !(forced ? forced === 'low' : small || known() === 'low');
  const attributes: WebGLContextAttributes = { alpha: false, antialias, depth: true, stencil: false, powerPreference: 'high-performance', failIfMajorPerformanceCaveat: !software };
  await idle();
  const card = software ? 'yes' : await probe(attributes);
  if (card === 'no') { flat(); return liteFilm(); }
  const gl = canvas.getContext('webgl2', attributes) as WebGL2RenderingContext | null;
  const info = gl?.getExtension('WEBGL_debug_renderer_info');
  if (!gl || (!software && SOFTWARE.test(String(gl.getParameter(info?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER))))) {
    try { localStorage.removeItem('dress-gl'); } catch { /* Nothing was kept. */ }
    gl?.getExtension('WEBGL_lose_context')?.loseContext();
    flat();
    return liteFilm();
  }
  if (!software) try { localStorage.setItem('dress-gl', 'yes'); } catch { /* The next page asks again. */ }
  delete root.dataset.flat;
  const tier = saving ? { ...TIERS.low } : startTier(gl);
  const [{ World }, { connectStages }] = await Promise.all([import('../scene/world'), import('./stage')]);
  root.dataset.tier = tier.id;
  root.dataset.world = 'loading';
  host.append(canvas);

  let world: WorldType | undefined;
  let ui: ReturnType<typeof connectStages> | undefined;
  /** Ends all listeners of the 3D view. */
  const end = new AbortController(), { signal } = end;
  const range = document.getElementById('former-range') as HTMLInputElement | null;
  const former = document.querySelector<HTMLElement>('[data-former]');
  const text = document.querySelector<HTMLElement>('[data-opening-text]');
  const replay = document.getElementById('former-replay') as HTMLButtonElement | null;
  let lastForm = -1, lastOut = -1;
  /** The visitor holds the form of the points with the slider, until the next scroll. */
  let manual = false;

  /** Back to the page without the 3D view: after a lost context, or if the start fails. */
  stop = () => {
    if (signal.aborted) return;
    // The old world must not stay in the memory because of this function.
    stop = () => {};
    end.abort();
    film?.detach();
    ui?.disconnect();
    canvas.remove();
    world?.dispose();
    delete (window as unknown as { __world?: WorldType }).__world;
    delete root.dataset.tier;
    for (const act of document.querySelectorAll('[data-drawn]')) act.removeAttribute('data-drawn');
    if (text) { text.style.removeProperty('--text-out'); text.inert = false; }
    if (former) former.hidden = true;
    flat();
    void liteFilm();
  };
  canvas.addEventListener('webglcontextlost', () => stop?.(), { signal });

  world = new World(host, canvas, gl, tier, {
    frame(dress, spots, form, live, q, opening) {
      ui?.frame(dress, spots, form, live, q);
      if (dress !== 'haku-patasi') return;
      const v = Math.round(form * 100);
      if (range && v !== lastForm && !manual) { range.value = String(v); lastForm = v; }
      // The title leaves as the points gather.
      const out = Math.round(Math.max(0, Math.min(1, 1 - (opening - 0.1) / 0.16)) * 50) / 50;
      if (out !== lastOut && text) { text.style.setProperty('--text-out', String(out)); text.inert = out < 0.05; lastOut = out; }
    },
    slower,
    // The canvas shows itself only with a picture on it. Until then the poster stays.
    first() { if (!signal.aborted) root.dataset.world = 'ready'; },
    drawn(act) { if (!signal.aborted) act.toggleAttribute('data-drawn', true); },
    ready(dress: DressId) { ui?.ready(dress); },
    points(dress: DressId) { ui?.points(dress); if (dress === 'haku-patasi' && former) former.hidden = false; },
  });
  const scene = world;
  ui = connectStages(scene, signal);
  const still = () => {
    const on = 'still' in root.dataset;
    scene.setStill(on);
    ui?.still(on);
    // Without motion there is nothing to replay. The slider still works.
    if (replay) replay.disabled = on;
  };
  still();
  addEventListener('dress:still', () => { still(); requestAnimationFrame(() => scene.resize()); }, { signal });
  range?.addEventListener('input', () => { manual = true; scene.form('haku-patasi', Number(range.value) / 100); }, { signal });
  addEventListener('scroll', () => { if (!manual) return; manual = false; lastForm = -1; scene.form('haku-patasi', null); }, { passive: true, signal });
  replay?.addEventListener('click', () => { manual = false; scene.replay('haku-patasi'); }, { signal });
  (window as unknown as { __world?: WorldType }).__world = scene;
  if (film) {
    scene.play(film);
    film.attach({
      has: (part) => scene.has(part),
      want: (part) => scene.want(part),
      wake: () => { scene.wake(); scene.nudge(); },
      setClock: (seconds) => scene.setClock(seconds),
    });
  }
  await scene.begin();
}

// The stop on the drawn path that is on the screen now.
const stops = [...document.querySelectorAll<HTMLAnchorElement>('[data-path-stop]')];
const seen = new Map<string, HTMLElement>();
for (const s of stops) { const el = document.getElementById(s.dataset.pathStop ?? ''); if (el) seen.set(el.id, el); }
let mark = '';
const sheet = document.getElementById('sheet');
/** Their places on the page. They change only with the layout. */
const tops = new Map<string, number>();
let sheetTop = Infinity;
const place = () => {
  for (const [id, el] of seen) tops.set(id, el.getBoundingClientRect().top + scrollY);
  sheetTop = sheet ? sheet.getBoundingClientRect().top + scrollY : Infinity;
  track();
};
const track = () => {
  root.toggleAttribute('data-past', sheetTop < scrollY + 60);
  let now = '';
  for (const [id, top] of tops) if (top <= scrollY + innerHeight * 0.45) now = id;
  if (now === mark) return;
  mark = now;
  for (const s of stops) if (s.dataset.pathStop === now) s.setAttribute('aria-current', 'true'); else s.removeAttribute('aria-current');
};
addEventListener('scroll', track, { passive: true });
new ResizeObserver(place).observe(document.body);
place();
function broken(e: unknown): void {
  if (stop) stop(); else { flat(); void liteFilm(); }
  if (import.meta.env.DEV || query.has('debug')) console.warn(e);
}
start().catch(broken);
