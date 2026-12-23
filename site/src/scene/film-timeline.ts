// The script of the film. filmAt(seconds) gives the whole picture for one moment. It has no state and no three.js,
// and it writes into one object, so a frame makes no garbage.
import type { DressId, PlaceId } from './types';

export const DURATION = 54;

const clamp = (v: number) => Math.min(1, Math.max(0, v));
/** Slow at both ends, without a jump in speed. */
export const ease = (v: number) => { const x = clamp(v); return x * x * x * (10 + x * (6 * x - 15)); };
const ramp = (a: number, b: number, t: number) => ease((t - a) / (b - a));
const smooth = (a: number, b: number, v: number) => { const t = clamp((v - a) / (b - a)); return t * t * (3 - 2 * t); };

/** A smooth curve through [time, value] pairs. It never swings past a value, and it rests where two values are equal. */
type Track = (t: number) => number;
function track(...keys: [number, number][]): Track {
  const n = keys.length, x = keys.map((k) => k[0]), y = keys.map((k) => k[1]);
  const d = x.slice(1).map((v, i) => (y[i + 1]! - y[i]!) / (v - x[i]!));
  const m = x.map((_, i) => (i === 0 || i === n - 1 || d[i - 1]! * d[i]! <= 0 ? 0 : 2 / (1 / d[i - 1]! + 1 / d[i]!)));
  return (t) => {
    if (t <= x[0]!) return y[0]!;
    if (t >= x[n - 1]!) return y[n - 1]!;
    let i = 0;
    while (t > x[i + 1]!) i++;
    const h = x[i + 1]! - x[i]!, u = (t - x[i]!) / h, v = u * u, w = v * u;
    return (2 * w - 3 * v + 1) * y[i]! + (w - 2 * v + u) * h * m[i]! + (3 * v - 2 * w) * y[i + 1]! + (w - v) * h * m[i + 1]!;
  };
}

export const chapters = [
  { id: 'threads', at: 0 },
  { id: 'haku', at: 4 },
  { id: 'gunyu', at: 15 },
  { id: 'bakkhu', at: 27 },
  { id: 'steps', at: 38 },
  { id: 'score', at: 45 },
  { id: 'together', at: 49.2 },
] as const;

/** The words on the screen: name, first moment, last moment. Two of them never show at the same time. */
export const cues = [
  { id: 'title', from: -0.9, to: 3.9 },
  { id: 'haku', from: 5.4, to: 10 },
  { id: 'haku_edge', from: 10.7, to: 12.2 },
  { id: 'haku_sash', from: 12.6, to: 14 },
  { id: 'gunyu', from: 18.4, to: 22.8 },
  { id: 'gunyu_part', from: 23.3, to: 25.9 },
  { id: 'bakkhu', from: 30.2, to: 34.7 },
  { id: 'bakkhu_part', from: 35.2, to: 37.7 },
  { id: 'question', from: 39, to: 41.4 },
  { id: 'steps', from: 41.8, to: 44.9 },
  { id: 'score', from: 45.3, to: 49.1 },
  { id: 'finale', from: 49.8, to: 53.1 },
] as const;
const FADE = 0.4;

/** A point on the dress that belongs to a line of words: from this moment, in metres. Between two moments it glides. */
const MARKS: Partial<Record<(typeof cues)[number]['id'], { dress: number; points: readonly (readonly [number, number, number, number])[] }>> = {
  haku_edge: { dress: 0, points: [[0, 0.02, 0.3, 0.17]] },
  haku_sash: { dress: 0, points: [[0, 0.055, 0.99, 0.15]] },
  gunyu_part: { dress: 1, points: [[0, 0, 1, 0.157], [24.5, 0, 1, 0.157], [25.1, 0.006, 1.19, 0.18]] },
  bakkhu_part: { dress: 2, points: [[0, -0.035, 1.243, 0.135], [36.3, -0.035, 1.243, 0.135], [36.9, 0, 1.199, 0.168]] },
};

/** Wipes of the woven band: from the old scene (above) to the next scene (below). */
export const WIPES = [[14.3, 15.9], [26.2, 27.8], [38, 39.4]] as const;

/** The parts that this second shows, as bits: 1, 2 and 4 are the three legs, 8 the hanging cloths, 16 the points of all dresses. */
export function needsAt(seconds: number): number {
  const t = ((seconds % DURATION) + DURATION) % DURATION;
  if (t < 3) return 0;
  if (t <= WIPES[0][0]) return 1;
  if (t < WIPES[0][1]) return 3;
  if (t <= WIPES[1][0]) return 2;
  if (t < WIPES[1][1]) return 6;
  if (t <= WIPES[2][0]) return 4;
  if (t < WIPES[2][1]) return 12;
  return t < 48.5 ? 8 : 24;
}
/** Good moments to go to when a part does not come. */
export const ENTRIES = [WIPES[0][1] + 0.1, WIPES[1][1] + 0.1, WIPES[2][1] + 0.1, DURATION] as const;

export interface FilmFigure { form: number; show: number; solid: boolean; x: number; yaw: number }
export interface FilmShot {
  scene: number;
  dress: DressId;
  from: PlaceId;
  to: PlaceId | null;
  mix: number;
  dim: number;
  light: number;
  blur: number;
  /** Height of a dress as a part of the free height of the screen. */
  size: number;
  /** If not 0: this many metres must fit into the width, or into `room` of it. */
  span: number;
  room: number;
  fx: number;
  fy: number;
  /** Place of that point on the screen, from the middle, as a part of the width and of the free height. */
  ax: number;
  ay: number;
  pitch: number;
  bx: number;
  bz: number;
  props: number;
  air: number;
  spread: number;
  strands: number;
  gather: number;
  gatherX: number;
  cloth: number;
  steps: [number, number, number];
  fray: number;
  gap: number;
  /** Moves the painting on the screen, as a part of its height, so that the dresses stand on its ground. */
  lift: number;
  figures: [FilmFigure, FilmFigure, FilmFigure];
}
const figure = (): FilmFigure => ({ form: 0, show: 0, solid: false, x: 0, yaw: 0 });
export const newFilmShot = (): FilmShot => ({
  scene: 0, dress: 'haku-patasi', from: 'courtyard', to: null, mix: 0, dim: 1, light: 1, blur: 0, size: 0.7, span: 0, room: 1,
  fx: 0, fy: 0.9, ax: 0, ay: 0, pitch: 0, bx: 0, bz: 0, props: 1, air: 1, spread: 1.1, strands: 0, gather: 0, gatherX: 0,
  cloth: 0, steps: [0, 0, 0], fray: 0, gap: 1.12, lift: 0, figures: [figure(), figure(), figure()],
});

export interface FilmFrame {
  time: number;
  chapter: number;
  /** The words that show now, or -1. */
  cue: number;
  opacity: number;
  /** 0 shows the score of the first setup, 1 the score of the last one. Between them only the marker moves. */
  count: number;
  /** The part of the dress that the words name. dress is -1 when there is none. */
  mark: { dress: number; x: number; y: number; z: number };
  /** How much of the names under the cloths shows. */
  tags: number;
  a: FilmShot;
  /** The next scene comes from below while the band goes up. 0 is no band. */
  b: FilmShot;
  weave: number;
}
export const newFilmFrame = (): FilmFrame => ({ time: 0, chapter: 0, cue: 0, opacity: 1, count: 0, mark: { dress: -1, x: 0, y: 0, z: 0 }, tags: 0, a: newFilmShot(), b: newFilmShot(), weave: 0 });

// ---------- the scenes. [wide, tall]
type Pair = [Track, Track];
const OPEN_SIZE = 0.4, OPEN_YAW = -0.62;

const haku = {
  size: [track([0, OPEN_SIZE], [1.6, 0.42], [8.2, 0.84], [9.9, 0.87], [11.3, 2.15], [12.3, 2.25], [13.4, 2.45], [15.9, 2.75]),
    track([0, OPEN_SIZE], [1.6, 0.42], [8.2, 0.66], [9.9, 0.68], [11.3, 1.55], [12.3, 1.62], [13.4, 1.75], [15.9, 1.95])] as Pair,
  fy: [track([0, 1], [3, 1], [8, 0.84], [9.8, 0.83], [11.3, 0.42], [12, 0.43], [13.3, 1.01], [15.9, 1.05]),
    track([0, 1], [3, 1], [8, 0.84], [9.8, 0.83], [11.3, 0.42], [12, 0.43], [13.3, 1.01], [15.9, 1.05])] as Pair,
  ax: [track([0, 0.1], [2, 0.1], [7, 0.18], [15.9, 0.18]), track([0, 0], [15.9, 0])] as Pair,
  ay: [track([0, -0.02], [3, -0.02], [8, 0], [15.9, 0]), track([0, -0.1], [8, -0.13], [15.9, -0.13])] as Pair,
  yaw: track([0, OPEN_YAW], [3, OPEN_YAW], [9.6, 0.16], [11.4, 0.34], [13.3, -0.08], [15.9, -0.3]),
  pitch: track([0, 0.02], [3, 0.02], [9, 0.05], [11.3, 0.13], [13.3, 0.03], [15.9, 0.01]),
  bz: track([0, 0], [3, 0.06], [9.8, 0.62], [13.4, 0.95], [15.9, 1.05]),
  bx: track([0, -0.16], [3, -0.14], [9.6, 0.1], [13.4, 0.2], [15.9, 0.22]),
  blur: track([9.9, 0], [11.4, 1], [15.9, 1]),
  form: track([3.1, 0], [5.6, 0.5], [8.4, 1]),
  dim: track([0, 0.64], [3.6, 0.68], [8.2, 1], [13.8, 1.02], [15.4, 1.22]),
};
const gunyu = {
  size: [track([14.3, 0.52], [18, 0.56], [21.6, 0.84], [22.8, 0.87], [24, 2.35], [24.6, 2.45], [25.5, 3.1], [27.8, 3.35]),
    track([14.3, 0.48], [18, 0.5], [21.6, 0.67], [22.8, 0.68], [24, 1.7], [24.6, 1.78], [25.5, 2.25], [27.8, 2.4])] as Pair,
  fy: track([14.3, 1.05], [18, 1], [21.6, 0.84], [22.8, 0.84], [24, 0.97], [24.6, 0.98], [25.5, 1.25], [27.8, 1.27]),
  yaw: track([14.3, 0.7], [17.6, 0.62], [22.4, -0.12], [24, -0.3], [25.5, 0.06], [27.8, 0.22]),
  pitch: track([14.3, 0.02], [21.6, 0.06], [24, 0.02], [27.8, 0]),
  bz: track([14.3, 0], [16.2, 0.55], [17.9, 1.1], [27.8, 1.1]),
  bz2: track([15.9, 0.05], [22.8, 0.6], [27.8, 0.95]),
  bx: track([14.3, 0.1], [22.4, -0.12], [27.8, -0.2]),
  blur: track([22.8, 0], [24.1, 1], [27.8, 1]),
  form: track([17.4, 0], [19.4, 0.5], [21.7, 1]),
  dim: track([14.3, 0.86], [17.6, 0.95], [21, 1.04], [26, 1.04], [27.6, 0.9]),
};
const bakkhu = {
  size: [track([26.2, 0.52], [29.6, 0.56], [33.4, 0.84], [34.6, 0.87], [35.8, 2.6], [36.5, 2.7], [37.4, 3.7], [39.4, 4]),
    track([26.2, 0.48], [29.6, 0.5], [33.4, 0.67], [34.6, 0.68], [35.8, 1.9], [36.5, 1.98], [37.4, 2.6], [39.4, 2.8])] as Pair,
  fy: track([26.2, 1.05], [29.6, 1], [33.4, 0.84], [34.6, 0.84], [35.8, 1.27], [36.4, 1.27], [37.4, 1.2], [39.4, 1.19]),
  yaw: track([26.2, -0.7], [29.4, -0.62], [34.2, 0.12], [35.8, 0.3], [37.4, -0.04], [39.4, -0.2]),
  pitch: track([26.2, 0.02], [33.4, 0.06], [35.8, 0.04], [39.4, 0.03]),
  bz: track([26.2, 0], [28.1, 0.55], [29.8, 1.1], [39.4, 1.1]),
  bz2: track([27.8, 0.05], [34.6, 0.6], [39.4, 0.95]),
  bx: track([26.2, -0.1], [34.2, 0.12], [39.4, 0.2]),
  blur: track([34.6, 0], [35.9, 1], [39.4, 1]),
  form: track([29.2, 0], [31.2, 0.5], [33.6, 1]),
  dim: track([26.2, 0.86], [29.6, 0.92], [33.4, 1.04], [37.6, 1.04], [39.2, 0.86]),
};
// The cloths hang where the three dresses will stand. At the end, all goes back to the first picture.
const court = {
  size: [track([38, 0.8], [51.6, 0.84], [54, OPEN_SIZE]), track([38, 0.66], [44.2, 0.67], [46, 0.72], [51.6, 0.76], [54, OPEN_SIZE])] as Pair,
  /** The width that must fit gets smaller when the three dresses are loose. */
  span: [track([38, 3.5], [45, 3.4], [52, 3.3], [54, 1.2]), track([44, 0.001], [46, 3.3], [48.8, 3.3], [50.8, 1.86], [52.4, 1.86], [54, 1])] as Pair,
  lift: [track([48.8, 0], [50.8, -0.035], [52, -0.035], [54, 0]), track([48.8, 0], [50.8, -0.15], [52, -0.15], [54, 0])] as Pair,
  fx: [track([38, 0], [54, 0]), track([38, -1.12], [40.3, -1.12], [41.6, 0], [42.3, 0], [43.5, 1.12], [44.4, 1.12], [45.9, 0], [54, 0])] as Pair,
  fy: [track([38, 0.93], [48.8, 0.93], [50.6, 0.86], [51.6, 0.86], [54, 1]), track([38, 0.9], [48.8, 0.9], [50.6, 0.86], [51.6, 0.86], [54, 1])] as Pair,
  ax: [track([38, 0.17], [51.8, 0.17], [54, 0.1]), track([38, 0], [54, 0])] as Pair,
  ay: [track([38, 0.01], [51.6, 0.01], [54, -0.02]), track([38, -0.13], [44.4, -0.13], [46, -0.16], [48.8, -0.16], [50.8, -0.13], [54, -0.1])] as Pair,
  pitch: track([38, 0.01], [46, 0.04], [54, 0.02]),
  bz: track([38, 0.1], [46, 0.38], [51.4, 0.42], [54, 0]),
  bx: track([38, 0.18], [46, 0], [51, -0.1], [54, -0.16]),
  dim: track([38, 0.66], [41, 0.68], [45, 0.84], [50.6, 0.96], [51.8, 0.94], [54, 0.64]),
  fray: track([48.8, 0], [51, 1]),
  form: track([48.6, 0.3], [51.2, 1], [51.7, 1], [54, 0]),
  show: track([48.7, 0], [50, 1], [54, 1]),
  rest: track([48.7, 0], [50, 1], [52.1, 1], [53.6, 0]),
  gap: [track([38, 1.12], [48.8, 1.12], [51, 1.02], [54, 1.02]), track([38, 1.12], [48.8, 1.12], [50.8, 0.6], [54, 0.6])] as Pair,
  home: track([51.8, 1], [54, 0]),
};

const DRESSES: DressId[] = ['haku-patasi', 'gunyu-cholo', 'bakkhu'];

function solo(s: FilmShot, i: number, form: number, yaw: number): void {
  s.dress = DRESSES[i]!;
  for (let k = 0; k < 3; k++) {
    const f = s.figures[k]!;
    f.form = k === i ? form : 0; f.show = k === i ? 1 : 0; f.solid = k === i; f.x = 0; f.yaw = k === i ? yaw : 0;
  }
  s.cloth = 0; s.fray = 0; s.gap = 1.12; s.span = 0; s.room = 1; s.lift = 0; s.fx = 0; s.gatherX = 0;
  s.steps[0] = s.steps[1] = s.steps[2] = 0;
}

function sceneAt(s: FilmShot, scene: number, t: number, tall: boolean): void {
  const k = tall ? 1 : 0;
  s.scene = scene;
  s.to = null; s.mix = 0;
  if (scene === 0) {
    const c = haku, form = c.form(t);
    solo(s, 0, form, c.yaw(t));
    s.from = 'courtyard';
    s.dim = c.dim(t); s.light = 0.6 + 0.4 * Math.min(1, s.dim) + 0.4 * Math.max(0, s.dim - 1); s.blur = c.blur(t);
    s.size = c.size[k]!(t); s.fy = c.fy[k]!(t); s.ax = c.ax[k]!(t); s.ay = c.ay[k]!(t);
    s.pitch = c.pitch(t); s.bx = c.bx(t); s.bz = c.bz(t);
    s.props = smooth(4.6, 7.2, t); s.air = 1; s.spread = 1.5;
    s.strands = 1 - ramp(7.4, 9.4, t); s.gather = ramp(3, 8.6, t);
  } else if (scene === 3) {
    const c = court;
    solo(s, 0, 0, 0);
    s.from = 'courtyard';
    s.dim = c.dim(t); s.light = 0.6 + 0.4 * s.dim; s.blur = 0;
    s.size = c.size[k]!(t); s.span = c.span[k]!(t); s.room = tall ? 0.94 : 0.635;
    s.fx = c.fx[k]!(t); s.fy = c.fy[k]!(t); s.ax = c.ax[k]!(t); s.ay = c.ay[k]!(t);
    s.pitch = c.pitch(t); s.bx = c.bx(t); s.bz = c.bz(t);
    s.props = 0; s.air = 1; s.spread = 1.5; s.lift = c.lift[k]!(t);
    s.cloth = t < 51.4 ? 1 : 0; s.fray = c.fray(t); s.gap = c.gap[k]!(t);
    if (tall) {
      // The camera walks along the line. Each cloth finishes while it is in the middle.
      s.steps[0] = 3 * ramp(38.4, 40.5, t); s.steps[1] = 3 * ramp(40.1, 42.4, t); s.steps[2] = 3 * ramp(41.9, 44.3, t);
    } else {
      s.steps[0] = 3 * ramp(39.4, 43.6, t); s.steps[1] = 3 * ramp(39.9, 44.1, t); s.steps[2] = 3 * ramp(40.4, 44.6, t);
    }
    const form = c.form(t), home = c.home(t), rest = c.rest(t);
    for (let i = 0; i < 3; i++) {
      const f = s.figures[i]!;
      f.form = form; f.solid = false;
      f.show = i === 0 ? c.show(t) : rest;
      f.x = (i - 1) * s.gap * (i === 0 ? home : 1);
      f.yaw = (0.34 - 0.34 * i) * 0.6 + 0.12 * ramp(49, 53, t);
    }
    s.strands = ramp(51.6, 53.8, t); s.gather = 1 - ramp(51.4, 54, t);
    s.gatherX = 0;
  } else {
    const c = scene === 1 ? gunyu : bakkhu, start = scene === 1 ? 14.3 : 26.2;
    const form = c.form(t), mix = ramp(start + 1.5, start + 3.7, t);
    solo(s, scene, form, c.yaw(t));
    if (mix >= 1) s.from = scene === 1 ? 'terraces' : 'highland';
    else {
      s.from = scene === 1 ? 'trail' : 'pass';
      if (mix > 0) { s.to = scene === 1 ? 'terraces' : 'highland'; s.mix = mix; }
    }
    s.dim = c.dim(t); s.light = 0.5 + 0.5 * s.dim; s.blur = c.blur(t);
    s.size = c.size[k]!(t); s.fy = c.fy(t);
    s.ax = tall ? 0 : scene === 1 ? -0.18 : 0.18; s.ay = tall ? -0.13 : 0;
    s.pitch = c.pitch(t); s.bx = c.bx(t);
    s.bz = c.bz(t) + (c.bz2(t) - c.bz(t)) * mix;
    s.props = smooth(0.62, 1, mix); s.air = 1; s.spread = 1.2;
    s.figures[scene]!.show = ramp(start + 1.9, start + 3.5, t);
    s.strands = ramp(start + 0.4, start + 2.4, t) * (1 - ramp(start + 6.4, start + 7.6, t));
    s.gather = ramp(start + 2.9, start + 7.2, t);
  }
}

const shared = newFilmFrame();

/** The picture and the words at this second. Without `out`, each call writes into the same object. */
export function filmAt(seconds: number, tall: boolean, out: FilmFrame = shared): FilmFrame {
  const t = Number.isFinite(seconds) ? ((seconds % DURATION) + DURATION) % DURATION : 0;
  out.time = t;
  let scene = 0;
  out.weave = 0;
  for (let i = 0; i < WIPES.length; i++) {
    const wipe = WIPES[i]!;
    if (t >= wipe[1]) scene = i + 1;
    else if (t > wipe[0]) out.weave = ramp(wipe[0], wipe[1], t);
  }
  sceneAt(out.a, scene, t, tall);
  if (out.weave > 0) sceneAt(out.b, scene + 1, t, tall);
  out.chapter = 0;
  for (let i = 1; i < chapters.length; i++) if (t >= chapters[i]!.at) out.chapter = i;
  out.cue = -1; out.opacity = 0;
  for (let i = 0; i < cues.length; i++) {
    const c = cues[i]!;
    const at = i === 0 && t > DURATION - 1 ? t - DURATION : t;
    if (at <= c.from || at >= c.to) continue;
    out.cue = i;
    out.opacity = Math.min(ease((at - c.from) / FADE), ease((c.to - at) / FADE));
  }
  out.count = ramp(46.9, 47.6, t);
  out.tags = Math.min(ramp(39.6, 40.2, t), 1 - ramp(48.6, 49, t));
  const mark = out.cue < 0 ? undefined : MARKS[cues[out.cue]!.id];
  out.mark.dress = mark ? mark.dress : -1;
  if (mark) {
    let i = 0;
    while (i + 1 < mark.points.length && t >= mark.points[i + 1]![0]) i++;
    const p = mark.points[i]!, q = mark.points[i + 1] ?? p, k = q === p || p[0] === 0 ? 0 : ramp(p[0], q[0], t);
    out.mark.x = p[1] + (q[1] - p[1]) * k; out.mark.y = p[2] + (q[2] - p[2]) * k; out.mark.z = p[3] + (q[3] - p[3]) * k;
  }
  return out;
}

/** The height at the lower edge that belongs to the player, and on a short phone also to the words. */
export function wordRoom(width: number, height: number, top: number, bar: number): number {
  return width < height * 0.9 ? bar + Math.max(0, 650 - (height - top - bar)) * 0.45 : bar;
}
