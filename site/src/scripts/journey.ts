// Loads the 3D world after the page is idle, if the device can run it. Until then, and without it, the posters stay.
import type { World as WorldType } from '../scene/world';
import type { DressId, Tier } from '../scene/types';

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
  const nav = navigator as Nav;
  const cores = nav.hardwareConcurrency || 4, mem = nav.deviceMemory ?? 8;
  const touch = matchMedia('(pointer: coarse)').matches;
  const info = gl.getExtension('WEBGL_debug_renderer_info');
  const gpu = info ? String(gl.getParameter(info.UNMASKED_RENDERER_WEBGL)) : '';
  if (mem <= 3 || cores <= 3 || gl.getParameter(gl.MAX_TEXTURE_SIZE) < 8192) return TIERS.low;
  if (touch) return cores >= 6 && mem >= 6 ? { ...TIERS.mid, lite: true, points: 14000 } : TIERS.low;
  if (/Intel(?!.*Arc)|UHD|HD Graphics|Mali|Adreno [1-5]/i.test(gpu) || cores < 8) return TIERS.mid;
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

async function start(): Promise<void> {
  const host = document.getElementById('world');
  if (!host || query.get('gl') === 'off' || (navigator as Nav).connection?.saveData) return flat();
  await idle();
  const canvas = document.createElement('canvas');
  const software = query.get('gl') === 'software';
  const gl = canvas.getContext('webgl2', { alpha: false, antialias: true, depth: true, stencil: false, powerPreference: 'high-performance', failIfMajorPerformanceCaveat: !software });
  if (!gl) return flat();
  const tier = startTier(gl);
  root.dataset.tier = tier.id;
  const [{ World }, { connectStages }] = await Promise.all([import('../scene/world'), import('./stage')]);
  root.dataset.world = 'loading';
  host.append(canvas);

  let world: WorldType;
  let ui: ReturnType<typeof connectStages> | undefined;
  const range = document.getElementById('former-range') as HTMLInputElement | null;
  const former = document.querySelector<HTMLElement>('[data-former]');
  const text = document.querySelector<HTMLElement>('[data-opening-text]');
  const opening = document.querySelector<HTMLElement>('[data-act="opening"]');
  let lastForm = -1, lastOut = -1;
  world = new World(host, canvas, gl, tier, {
    frame(dress, spots, form, live, q) {
      ui?.frame(dress, spots, form, live, q);
      if (dress !== 'haku-patasi') return;
      const v = Math.round(form * 100);
      if (range && v !== lastForm && document.activeElement !== range) range.value = String(v);
      lastForm = v;
      // The title leaves as the points gather.
      const gone = opening ? Math.min(1, scrollY / Math.max(1, opening.offsetHeight - innerHeight)) : 0;
      const out = Math.round(Math.max(0, Math.min(1, 1 - (gone - 0.1) / 0.16)) * 50) / 50;
      if (out !== lastOut && text) { text.style.setProperty('--text-out', String(out)); text.inert = out < 0.05; lastOut = out; }
    },
    slower,
    drawn(act) { requestAnimationFrame(() => act.toggleAttribute('data-drawn', true)); },
    ready(dress: DressId) { ui?.ready(dress); if (dress === 'haku-patasi' && former) former.hidden = false; },
  });
  ui = connectStages(world);
  world.still = 'still' in root.dataset;
  addEventListener('dress:still', () => { world.setStill('still' in root.dataset); requestAnimationFrame(() => world.resize()); });
  range?.addEventListener('input', () => world.form('haku-patasi', Number(range.value) / 100));
  addEventListener('scroll', () => { if (document.activeElement !== range) return; range?.blur(); world.form('haku-patasi', null); }, { passive: true });
  document.getElementById('former-replay')?.addEventListener('click', () => world.replay('haku-patasi'));
  canvas.addEventListener('webglcontextlost', () => { flat(); canvas.remove(); world.dispose(); });
  (window as unknown as { __world?: WorldType }).__world = world;
  await world.begin();
  requestAnimationFrame(() => requestAnimationFrame(() => { root.dataset.world = 'ready'; }));
}

// The stop on the drawn path that is on the screen now.
const stops = [...document.querySelectorAll<HTMLAnchorElement>('[data-path-stop]')];
const seen = new Map<string, HTMLElement>();
for (const s of stops) { const el = document.getElementById(s.dataset.pathStop ?? ''); if (el) seen.set(el.id, el); }
let mark = '';
const sheet = document.getElementById('sheet');
const track = () => {
  root.toggleAttribute('data-past', !!sheet && sheet.getBoundingClientRect().top < 60);
  let now = '';
  for (const [id, el] of seen) if (el.getBoundingClientRect().top <= innerHeight * 0.45) now = id;
  if (now === mark) return;
  mark = now;
  for (const s of stops) if (s.dataset.pathStop === now) s.setAttribute('aria-current', 'true'); else s.removeAttribute('aria-current');
};
addEventListener('scroll', track, { passive: true });
track();
start().catch((e: unknown) => { flat(); if (import.meta.env.DEV || query.has('debug')) console.error(e); });
