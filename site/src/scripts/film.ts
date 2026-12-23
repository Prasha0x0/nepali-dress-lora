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
  /** The picture is on the canvas. */
  drawn(): void;
  /** x and y in CSS pixels: the named part of the dress, then the lower edge of the three cloths. */
  readonly spots: Float32Array;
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
  const score = find<HTMLElement>('[data-film-score]'), setup = find<HTMLElement>('[data-film-setup]');
  const marker = find<SVGCircleElement>('[data-film-marker]'), way = find<SVGPathElement>('[data-film-way]');
  const copy = find<HTMLElement>('.film-copy'), leader = find<SVGSVGElement>('[data-film-leader]');
  const line = find<SVGLineElement>('[data-film-leader] line'), dot = find<SVGCircleElement>('[data-film-leader] circle');
  const tags = Array.from(root.querySelectorAll<HTMLElement>('[data-film-tag]'));
  const panels = cues.map((c) => find<HTMLElement>(`[data-cue="${c.id}"]`));
  const names = chapters.map((c) => range.getAttribute(`data-name-${c.id}`) ?? '');
  const text = { play: button.dataset.play ?? '', pause: button.dataset.pause ?? '', time: range.dataset.time ?? '', failed: root.dataset.failed ?? '', late: root.dataset.late ?? '' };
  const from = Number(marker.dataset.from), to = Number(marker.dataset.to);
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
  const spots = new Float32Array(8);
  /** The call of __film.seek that waits for its picture. */
  let pending: { done(): void; lost(reason: Error): void } | undefined;
  /** The visitor holds the slider, or the button of the last line has the focus. The clock stands meanwhile. */
  let editing = false, reading = false, failed = false, rolled = scrollY > 6;
  const say = (words: string) => { const el = document.getElementById('live'); if (el) el.textContent = words; };
  const drop = (reason: string) => { pending?.lost(new Error(reason)); pending = undefined; };

  const wants = () => !own && !all && !held;
  const missing = (t: number): number => {
    const need = needsAt(t);
    let out = 0;
    for (let i = 0; i < PARTS.length; i++) if (need & PARTS[i]! && !engine?.has(PARTS[i]!)) out |= PARTS[i]!;
    return out;
  };

  // ---------- the words and the bar. Each value goes to the page only when it changes.
  const levels = new Int16Array(panels.length).fill(-1);
  let shownChapter = -1, shownTick = -1, shownScore = '', shownState = '', shownCount = -1, shownSecond = -1;
  function show(f: FilmFrame): void {
    for (let i = 0; i < panels.length; i++) {
      const level = i === f.cue ? Math.round(f.opacity * 50) : 0;
      if (level === levels[i]) continue;
      const panel = panels[i]!, was = levels[i]!;
      levels[i] = level;
      panel.style.setProperty('--show', String(level / 50));
      if ((was > 0) !== (level > 0) || was < 0) panel.toggleAttribute('data-on', level > 0);
    }
    if (f.cue >= 0 && cues[f.cue]!.id === 'score') count(f.count);
    pins(f);
    if (target === null) bar(f.time, f.chapter);
  }
  /** Only the marker moves between the two scores. The number is always one of the two that were measured. */
  function count(at: number): void {
    if (at === shownCount) return;
    shownCount = at;
    const x = (from + (to - from) * at).toFixed(1), last = at >= 0.5 ? 'to' : 'from';
    marker.setAttribute('cx', x);
    way.setAttribute('d', `M${from} 7H${x}`);
    if (last === shownScore) return;
    shownScore = last;
    score.textContent = score.dataset[last] ?? '';
    setup.textContent = setup.dataset[last] ?? '';
  }

  /** Where the thread of each label starts, measured only when the layout changes. */
  const starts = panels.map(() => ({ x: 0, y: 0, low: false }));
  function measure(): void {
    panels.forEach((panel, i) => {
      const low = phone.matches, x = panel.offsetLeft, y = panel.offsetTop + copy.offsetTop, right = panel.dataset.side === 'right';
      starts[i] = low ? { x: x + panel.offsetWidth / 2, y, low } : { x: right ? x - 4 : x + panel.offsetWidth + 4, y, low };
    });
  }
  let leading = -1, tagged = -1;
  function pins(f: FilmFrame): void {
    const start = f.cue < 0 ? undefined : starts[f.cue], x = spots[0]!, y = spots[1]!;
    // The thread ends on its part. If the part is off the picture or behind the label, there is no thread.
    const free = start && (start.low ? y < start.y - 24 : Math.abs(x - start.x) > 24) && y > copy.offsetTop + 6 && x > 6 && x < innerWidth - 6;
    const level = f.mark.dress < 0 || !free || rolled ? 0 : Math.round(f.opacity * 50);
    if (level !== leading) { leading = level; leader.style.opacity = String(level / 50); }
    if (level && start) {
      const k = Math.min(1, f.opacity * 1.2), ex = start.x + (x - start.x) * k, ey = start.y + (y - start.y) * k;
      line.setAttribute('x1', String(start.x)); line.setAttribute('y1', String(start.y));
      line.setAttribute('x2', ex.toFixed(1)); line.setAttribute('y2', ey.toFixed(1));
      dot.setAttribute('cx', ex.toFixed(1)); dot.setAttribute('cy', ey.toFixed(1));
    }
    const names = rolled ? 0 : Math.round(f.tags * 50);
    if (names !== tagged) { tagged = names; for (const t of tags) t.style.opacity = String(names / 50); }
    if (names) for (let i = 0; i < tags.length; i++) tags[i]!.style.transform = `translate(${spots[i * 2 + 2]!.toFixed(1)}px, ${spots[i * 2 + 3]!.toFixed(1)}px) translateX(-50%)`;
  }
  function bar(at: number, chapter: number, asked = false): void {
    const other = chapter !== shownChapter;
    if (other) { shownChapter = chapter; label.textContent = names[chapter]!; }
    const tick = Math.round(at * 10), second = Math.floor(tick / 10);
    if (tick !== shownTick) {
      shownTick = tick;
      // While the visitor drags, the slider is already there.
      if (Math.abs(range.valueAsNumber - at) > 0.05) range.value = String(tick / 10);
      transport.style.setProperty('--played', (at / DURATION).toFixed(4));
    }
    if (second === shownSecond && !other && !asked) return;
    shownSecond = second;
    range.setAttribute('aria-valuetext', `${text.time.replace('{s}', String(second))}, ${names[chapter]}`);
  }
  function controls(): void {
    if (failed) return;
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
      if (missing(target)) {
        waiting = true;
        if (asked < PATIENCE * 2) return;
        // It does not come. The picture stays where it is, and the slider goes back to it.
        target = null; waiting = false;
        if (time !== shownTick / 10) shownTick = -1;
        drop('This part of the film did not load');
        say(text.late);
        return;
      }
      time = target; target = null; waiting = false; rate = 1; detour = -1;
      if (held) engine?.setClock(time);
      // The second that was asked for shows first. The clock goes on with the next frame.
      return;
    }
    if (editing || reading || !wants() || !seen) return;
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
      if (waited > (lack & missed ? 0.2 : PATIENCE) && !around(lack) && waited > PATIENCE * 4) fail();
      return;
    }
    waited = 0; waiting = false;
    const next = time + dt * rate;
    if (!missing(next)) time = wrap(next);
  }
  /** Is there a later picture to go to? */
  function around(lack: number): boolean {
    for (let i = 0; i < ENTRIES.length; i++) {
      const at = ENTRIES[i]!;
      if (at <= time + 1 || missing(at) || (i === ENTRIES.length - 1 && time < 4)) continue;
      missed |= lack; waited = 0; waiting = false; rate = 1;
      detour = 0; detourTo = at;
      return true;
    }
    return false;
  }

  /** The end of the player. The poster, the title and the text of the film stay. */
  function fail(): void {
    if (failed) return;
    failed = true;
    engine = undefined; live = false; target = null; open = undefined;
    drop('The film cannot play');
    root.removeAttribute('data-live');
    root.dataset.state = 'failed';
    button.hidden = transport.hidden = true;
    const note = root.querySelector<HTMLElement>('[data-film-note]');
    if (note) { note.textContent = text.failed; note.hidden = false; }
    time = 0; held = true;
    show(filmAt(0, phone.matches, frame));
  }

  function toggle(): void {
    if (failed) return;
    const play = !!open || !wants();
    own = !play; held = false;
    if (play && all) document.querySelector<HTMLButtonElement>('#still-toggle')?.click();
    try { if (own) localStorage.setItem(KEY, 'paused'); else localStorage.removeItem(KEY); } catch { /* The choice lasts for this page. */ }
    if (play && open) { const start = open; open = undefined; start(); }
    controls();
    engine?.wake();
  }
  function seek(seconds: number): void {
    if (failed || !Number.isFinite(seconds)) { drop('The film cannot play'); return; }
    target = wrap(Math.min(seconds, DURATION - 0.05));
    asked = 0;
    let chapter = 0;
    for (let i = 1; i < chapters.length; i++) if (target >= chapters[i]!.at) chapter = i;
    bar(target, chapter, true);
    if (open) { const start = open; open = undefined; start(); }
    const need = missing(target);
    for (const part of PARTS) if (need & part) engine?.want(part);
    controls();
    engine?.wake();
  }

  button.addEventListener('click', toggle);
  root.addEventListener('keydown', (e) => {
    if (failed || e.target !== root || e.repeat || e.ctrlKey || e.metaKey || e.altKey || (e.key !== ' ' && e.key.toLowerCase() !== 'k')) return;
    e.preventDefault();
    toggle();
  });
  range.addEventListener('input', () => { drop('Another second was chosen'); seek(range.valueAsNumber); });
  // While the visitor holds the slider, the film does not move it away.
  const hold = (on: boolean) => () => { if (editing === on) return; editing = on; engine?.wake(); };
  range.addEventListener('pointerdown', hold(true));
  range.addEventListener('keydown', (e) => { if (/^(Arrow|Home$|End$|Page)/.test(e.key)) hold(true)(); });
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture', 'keyup', 'blur', 'change']) range.addEventListener(type, hold(false));
  addEventListener('pointerup', hold(false));
  // A button with the focus must not go away under the visitor.
  const go = root.querySelector<HTMLElement>('.film-go');
  go?.addEventListener('focus', () => { reading = true; });
  go?.addEventListener('blur', () => { reading = false; engine?.wake(); });
  const choices = () => { own = saved(KEY) === 'paused'; all = saved(STILL) === '1'; controls(); engine?.wake(); };
  addEventListener('dress:still', () => { all = saved(STILL) === '1'; controls(); engine?.wake(); });
  // The visitor can have chosen on another page, or in another tab.
  addEventListener('pageshow', (e) => { if (e.persisted) choices(); });
  addEventListener('storage', (e) => { if (e.key === KEY || e.key === STILL) choices(); });
  addEventListener('scroll', () => { rolled = scrollY > 6; }, { passive: true });
  const sizes = new ResizeObserver(measure);
  sizes.observe(copy);
  for (const p of panels) sizes.observe(p);
  // The film rests when most of it is off the screen.
  new IntersectionObserver((entries) => { seen = entries.at(-1)!.intersectionRatio >= 0.3; document.documentElement.toggleAttribute('data-filming', seen); engine?.wake(); }, { threshold: [0, 0.3, 1] }).observe(root);
  const details = root.querySelector('details');
  root.addEventListener('keydown', (e) => { if (e.key === 'Escape' && details?.open) { details.open = false; details.querySelector('summary')?.focus(); } });

  if (mode !== null) {
    window.__film = {
      get time() { return time; },
      get state() { return root.dataset.state ?? ''; },
      seek: (seconds) => new Promise<void>((done, lost) => {
        drop('Another second was chosen');
        held = true;
        pending = { done, lost };
        seek(seconds);
      }),
    };
  }
  button.hidden = false;
  transport.hidden = false;
  controls();

  return {
    spots,
    get playing() { return !failed && ((wants() && seen && !reading) || target !== null); },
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
      if (failed) return;
      // The poster stays until the canvas shows the second that the visitor asked for.
      if (!live && target !== null) { controls(); return; }
      if (!live) { live = true; root.toggleAttribute('data-live', true); }
      show(frame);
      controls();
      if (target === null && pending) { const { done } = pending; pending = undefined; done(); }
    },
    attach(e) {
      engine = e; open = undefined;
      if (target !== null) for (const part of PARTS) if (missing(target) & part) e.want(part);
      controls();
    },
    detach() {
      if (failed) return;
      // The next engine must load the present picture first.
      target ??= time; asked = 0; detour = -1;
      engine = undefined; live = false; waiting = false; root.removeAttribute('data-live'); controls(); },
    gate(start) { open = start; controls(); },
    fail,
  };
}
