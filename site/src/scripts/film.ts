// The player of the opening film. It owns the time, the words and the controls. The picture comes from the 3D world
// (the same canvas as the path below) or, on a device without a usable graphics card, from film-lite.
import { chapters, cues, DURATION, ENTRIES, ease, filmAt, needsAt, newFilmFrame, type FilmFrame } from '../scene/film-timeline';

/** What draws the film. Parts are the bits of needsAt. */
export interface FilmEngine {
  has(part: number): boolean;
  /** Load this part now. */
  want(part: number): void;
  /** The visitor started or stopped the film, or went to another second. */
  wake(): void;
  /** Drifting threads and wind stand at this time. For pictures that must be the same each time. */
  setClock(seconds: number): void;
}

export interface Film {
  readonly playing: boolean;
  frame(dt: number): FilmFrame;
  drawn(): void;
  attach(engine: FilmEngine): void;
  /** The engine is gone: the poster shows until the next one comes. */
  detach(): void;
  /** Nothing loads until the visitor asks for the film. */
  gate(go: () => void): void;
  /** No engine works on this device. */
  fail(): void;
}

declare global {
  interface Window { __film?: { seek(seconds: number): Promise<void>; readonly time: number; readonly state: string } }
}

const KEY = 'dress-film', STILL = 'dress-still';
const PARTS = [1, 2, 4, 8, 16] as const;
/** After this time, the film goes on without a part that does not come. */
const PATIENCE = 9;
const saved = (key: string): string | null => { try { return localStorage.getItem(key); } catch { return null; } };

export function mountFilm(root: HTMLElement): Film {
  const find = <T extends Element>(selector: string): T => {
    const el = root.querySelector<T>(selector);
    if (!el) throw new Error(`Missing ${selector} in the film`);
    return el;
  };
  const button = find<HTMLButtonElement>('[data-film-toggle]');
  const word = find<HTMLElement>('[data-film-action]');
  const transport = find<HTMLElement>('[data-film-transport]');
  const range = find<HTMLInputElement>('[data-film-range]');
  const label = find<HTMLElement>('[data-film-chapter]');
  const score = find<HTMLElement>('[data-film-score]');
  const panels = cues.map((c) => find<HTMLElement>(`[data-cue="${c.id}"]`));
  const names = chapters.map((c) => range.getAttribute(`data-name-${c.id}`) ?? '');
  const text = { play: button.dataset.play ?? '', pause: button.dataset.pause ?? '', time: range.dataset.time ?? '', failed: root.dataset.failed ?? '' };
  const from = Number(score.dataset.from), to = Number(score.dataset.to);
  const phone = matchMedia('(max-aspect-ratio: 9/10)');

  const mode = new URLSearchParams(location.search).get('film');
  const capture = mode !== null && mode.trim() !== '' && Number.isFinite(Number(mode));
  const wrap = (v: number) => ((v % DURATION) + DURATION) % DURATION;

  let time = 0, rate = 1, waited = 0;
  /** The visitor went to this second, and its parts are still on their way. */
  let target: number | null = capture ? wrap(Number(mode)) : null, asked = 0;
  let own = saved(KEY) === 'paused', all = saved(STILL) === '1', held = capture;
  let engine: FilmEngine | undefined, open: (() => void) | undefined;
  let seen = true, waiting = false, live = false;
  /** Parts that did not come. The next round does not wait for them again. */
  let missed = 0;
  /** The way around a missing part: the woven band goes from the present picture to a later one. */
  let detour = -1, detourTo = 0;
  const frame = newFilmFrame(), other = newFilmFrame(), first = frame.b;
  let landed: (() => void)[] = [];

  const wants = () => !own && !all && !held;
  const missing = (t: number): number => {
    const need = needsAt(t);
    let out = 0;
    for (let i = 0; i < PARTS.length; i++) if (need & PARTS[i]! && !engine?.has(PARTS[i]!)) out |= PARTS[i]!;
    return out;
  };

  // ---------- the words and the bar. Each value goes to the page only when it changes.
  const levels = new Int16Array(panels.length).fill(-1);
  let shownChapter = -1, shownTick = -1, shownScore = '', shownState = '';
  function show(f: FilmFrame): void {
    for (let i = 0; i < panels.length; i++) {
      const level = i === f.cue ? Math.round(f.opacity * 50) : 0;
      if (level === levels[i]) continue;
      const panel = panels[i]!, was = levels[i]!;
      levels[i] = level;
      panel.style.setProperty('--show', String(level / 50));
      if ((was > 0) !== (level > 0) || was < 0) panel.toggleAttribute('data-on', level > 0);
    }
    const value = (from + (to - from) * f.count).toFixed(2);
    if (value !== shownScore && f.cue >= 0 && cues[f.cue]!.id === 'score') {
      shownScore = value;
      score.textContent = value;
      root.style.setProperty('--count', f.count.toFixed(3));
    }
    if (target === null) bar(f.time, f.chapter);
  }
  function bar(at: number, chapter: number): void {
    if (chapter !== shownChapter) { shownChapter = chapter; label.textContent = names[chapter]!; }
    const tick = Math.round(at * 10);
    if (tick === shownTick) return;
    shownTick = tick;
    range.value = String(tick / 10);
    transport.style.setProperty('--played', (at / DURATION).toFixed(4));
    // A screen reader reads the time when the visitor moves the slider, not ten times in a second.
    if (tick % 10 === 0 || !wants()) range.setAttribute('aria-valuetext', `${text.time.replace('{s}', String(Math.floor(at)))}, ${names[chapter]}`);
  }
  function controls(): void {
    const on = wants() && !open;
    const state = open ? 'closed' : on ? (waiting || !live ? 'waiting' : 'playing') : 'paused';
    if (state === shownState) return;
    shownState = state;
    root.dataset.state = state;
    word.textContent = on ? text.pause : text.play;
    button.dataset.action = on ? 'pause' : 'play';
  }

  // ---------- time
  function advance(dt: number): void {
    if (target !== null) {
      asked += dt;
      if (!missing(target)) {
        time = target; target = null; waiting = false; rate = 1; detour = -1;
        if (held) engine?.setClock(time);
      } else {
        waiting = true;
        if (asked > PATIENCE * 2) { target = null; waiting = false; }
        return;
      }
    }
    if (!wants() || !seen) return;
    if (detour >= 0) {
      detour += dt / 1.5;
      if (detour < 1) return;
      time = wrap(detourTo); detour = -1;
    }
    const lack = missing(time + 0.45);
    rate += ((lack ? 0 : 1) - rate) * (1 - Math.exp(-dt * 7));
    if (lack && rate < 0.03) {
      rate = 0;
      waited += dt;
      waiting = waited > 0.4;
      if (waited > (lack & missed ? 0.2 : PATIENCE)) around(lack);
      return;
    }
    waited = 0; waiting = false;
    const next = time + dt * rate;
    if (!missing(next)) time = wrap(next);
  }
  function around(lack: number): void {
    for (let i = 0; i < ENTRIES.length; i++) {
      const at = ENTRIES[i]!;
      if (at <= time + 1 || missing(at) || (i === ENTRIES.length - 1 && time < 4)) continue;
      missed |= lack; waited = 0; waiting = false; rate = 1;
      detour = 0; detourTo = at;
      return;
    }
  }

  function toggle(): void {
    const play = !!open || !wants();
    own = !play; held = false;
    if (play && all) document.querySelector<HTMLButtonElement>('#still-toggle')?.click();
    try { if (own) localStorage.setItem(KEY, 'paused'); else localStorage.removeItem(KEY); } catch { /* The choice lasts for this page. */ }
    if (play && open) { const go = open; open = undefined; go(); }
    controls();
    engine?.wake();
  }
  function seek(seconds: number): void {
    target = wrap(Math.min(seconds, DURATION - 0.05));
    asked = 0;
    let chapter = 0;
    for (let i = 1; i < chapters.length; i++) if (target >= chapters[i]!.at) chapter = i;
    bar(target, chapter);
    if (open) { const go = open; open = undefined; go(); }
    const need = missing(target);
    for (const part of PARTS) if (need & part) engine?.want(part);
    controls();
    engine?.wake();
  }

  button.addEventListener('click', toggle);
  root.addEventListener('keydown', (e) => {
    if (e.target !== root || e.repeat || e.ctrlKey || e.metaKey || e.altKey || (e.key !== ' ' && e.key.toLowerCase() !== 'k')) return;
    e.preventDefault();
    toggle();
  });
  range.addEventListener('input', () => seek(range.valueAsNumber));
  addEventListener('dress:still', () => { all = saved(STILL) === '1'; controls(); engine?.wake(); });
  // The film rests when most of it is off the screen.
  new IntersectionObserver((entries) => { seen = entries.at(-1)!.intersectionRatio >= 0.3; document.documentElement.toggleAttribute('data-filming', seen); engine?.wake(); }, { threshold: [0, 0.3, 1] }).observe(root);
  const reading = root.querySelector('details');
  root.addEventListener('keydown', (e) => { if (e.key === 'Escape' && reading?.open) { reading.open = false; reading.querySelector('summary')?.focus(); } });

  if (mode !== null) {
    window.__film = {
      get time() { return time; },
      get state() { return root.dataset.state ?? ''; },
      seek: (seconds) => new Promise((done) => { held = true; landed.push(done); seek(seconds); }),
    };
  }
  button.hidden = false;
  transport.hidden = false;
  controls();

  return {
    get playing() { return (wants() && seen) || target !== null; },
    frame(dt) {
      advance(dt);
      filmAt(time, phone.matches, frame);
      frame.b = first;
      if (detour >= 0) {
        frame.b = filmAt(detourTo, phone.matches, other).a;
        frame.weave = Math.max(0.001, ease(detour));
        frame.cue = -1;
      }
      return frame;
    },
    drawn() {
      if (!live) { live = true; root.toggleAttribute('data-live', true); }
      show(frame);
      controls();
      if (target === null && landed.length) { const all = landed; landed = []; for (const done of all) done(); }
    },
    attach(e) {
      engine = e; open = undefined;
      if (target !== null) for (const part of PARTS) if (missing(target) & part) e.want(part);
      controls();
    },
    detach() { engine = undefined; live = false; waiting = false; root.removeAttribute('data-live'); controls(); },
    gate(go) { open = go; controls(); },
    fail() {
      engine = undefined; live = false;
      root.removeAttribute('data-live');
      root.dataset.state = shownState = 'failed';
      button.hidden = transport.hidden = true;
      const note = root.querySelector<HTMLElement>('[data-film-note]');
      if (note) { note.textContent = text.failed; note.hidden = false; }
      filmAt(0, phone.matches, frame);
      show(frame);
    },
  };
}
