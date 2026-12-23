// The film without a graphics card. The processor draws on two 2D canvases: the painted places, and above them the
// thread points of the dresses in a small picture. It uses the same script as the 3D film, and it saves work when it is slow.
import film from '../data/film-steps.json';
import areas from '../data/film-stills.json';
import type { Film } from '../scripts/film';
import { artUrl, cloudUrl, stepUrls } from './assets';
import { wordRoom, type FilmFrame, type FilmShot } from './film-timeline';
import type { DressId, PlaceId } from './types';

/** The finished 3D dresses as pictures, for the moments when no thread moves. */
const files = import.meta.glob<string>('../assets/film/stills/*.webp', { query: '?url', import: 'default', eager: true });
interface Still { img: Picture; box: number[]; whole: boolean }

const DRESSES: DressId[] = ['haku-patasi', 'gunyu-cholo', 'bakkhu'];
const LEGS: PlaceId[][] = [['courtyard'], ['trail', 'terraces'], ['pass', 'highland']];
const YARN: Record<DressId, readonly [string, string, string]> = {
  'haku-patasi': ['#c2362a', '#f3e6d0', '#d9a441'], 'gunyu-cholo': ['#b3241d', '#f2c230', '#5f8a3a'], bakkhu: ['#3f62ad', '#e7e2d2', '#d08a3c'],
};
/** Warp and weft of the band after each scene. */
const BAND = [['#241d20', '#d8362a'], ['#b3241d', '#2a4688'], ['#1f3366', '#a62b22'], ['#241d20', '#d8362a']] as const;
const MIST: Partial<Record<PlaceId, string>> = { terraces: '#eef6f6', highland: '#a9bfe6' };
const HEM = ['#c2362a', '#f2c230', '#3f62ad'];
const STATES = 8, HEADER = 32, H = 1.655;
const CLOTH = { width: 1, height: 1.5, top: 1.68 };

const clamp = (v: number) => Math.min(1, Math.max(0, v));
const smooth = (a: number, b: number, v: number) => { const t = clamp((v - a) / (b - a)); return t * t * (3 - 2 * t); };
const hash = (n: number) => { const x = Math.sin(n * 127.1) * 43758.5453; return x - Math.floor(x); };

interface Points { n: number; raw: Uint16Array; min: Float32Array; range: Float32Array; rgb: Uint8Array }

async function points(id: DressId, signal: AbortSignal): Promise<Points> {
  const r = await fetch(cloudUrl(id, true), { signal });
  if (!r.ok) throw new Error(`${id}: ${r.status}`);
  const data = await r.arrayBuffer(), head = new DataView(data, 0, HEADER), n = head.getUint32(0, true);
  const raw = new Uint16Array(data, HEADER, n * STATES * 4), rgb = new Uint8Array(n * STATES * 3);
  for (let i = 0; i < n * STATES; i++) {
    const c = raw[i * 4 + 3]!;
    rgb[i * 3] = ((c >> 11) * 255) / 31; rgb[i * 3 + 1] = (((c >> 5) & 63) * 255) / 63; rgb[i * 3 + 2] = ((c & 31) * 255) / 31;
  }
  const f = (o: number) => head.getFloat32(o, true);
  return { n, raw, min: new Float32Array([f(8), f(12), f(16)]), range: new Float32Array([f(20), f(24), f(28)]), rgb };
}

type Picture = ImageBitmap | HTMLImageElement;

/** Decoded outside the main thread, so no frame waits for it. */
async function picture(url: string, signal: AbortSignal): Promise<Picture> {
  const r = await fetch(url, { signal });
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const file = await r.blob();
  try { return await createImageBitmap(file); } catch {
    const img = new Image();
    img.src = url;
    await img.decode();
    return img;
  }
}

export function startLite(slot: HTMLElement, player: Film): void {
  const back = document.createElement('canvas'), front = document.createElement('canvas');
  const paint = back.getContext('2d', { alpha: false }), ink = front.getContext('2d');
  if (!paint || !ink) { player.fail(); return; }
  slot.append(back, front);
  /** Ends the listeners, the downloads and the clock of this film. */
  const end = new AbortController(), { signal } = end;
  const fail = () => {
    if (signal.aborted) return;
    end.abort();
    cancelAnimationFrame(raf);
    sizes.disconnect();
    back.remove(); front.remove();
    player.fail();
  };

  const plates = new Map<PlaceId, Picture>(), dresses: (Points | undefined)[] = [undefined, undefined, undefined];
  const cloths: Picture[][] = [];
  const stills: Still[][] = [[], [], []];
  /** How far the picture of each dress has replaced its stitches. */
  const real = new Float32Array(3), came = new Float32Array(3);
  const jobs = new Map<number, Promise<void>>();
  let w = 1, h = 1, dpr = 1, k = 1, safeTop = 0, safeBottom = 0;
  /** The first layout decides which paintings come, as in the 3D film. */
  const tall = innerWidth < innerHeight * 0.9;
  let pw = 1, ph = 1, image = ink.createImageData(1, 1), pixels = new Uint32Array(image.data.buffer), depth = new Float32Array(1);
  let clock = 0, last = 0, raf = 0, dirty = 2, cost = 0, slow = 0, step = 1, pace = 1000 / 30, size = 640, ready = false, resized = true;

  /** The first use of a picture costs time, so it happens once when the picture comes, one picture in one frame. */
  let queue: Promise<unknown> = Promise.resolve();
  const get = async (url: string): Promise<Picture> => {
    const img = await picture(url, signal);
    const turn = queue.then(() => new Promise<void>((done) => requestAnimationFrame(() => { if (!signal.aborted) paint.drawImage(img, 0, 0, 1, 1); done(); })));
    queue = turn;
    if (!document.hidden) await turn;
    return img;
  };

  // ---------- loading. The parts are the bits of needsAt.
  /** The film also works without these pictures, so nothing waits for them. */
  const still = async (i: number): Promise<void> => {
    if (stills[i]!.length) return;
    const id = DRESSES[i]!, all: Still[] = [];
    try {
      for (const a of areas[id]) {
        const url = files[`../assets/film/stills/${id}-${a.id}.webp`];
        if (url) all.push({ img: await get(url), box: a.box, whole: a.id === 'whole' });
      }
      stills[i] = all;
      wake();
    } catch { /* The stitches stay. */ }
  };
  const load = (part: number): Promise<void> => {
    let job = jobs.get(part);
    if (!job) {
      job = (async () => {
        if (part === 8) {
          const all = await Promise.all(stepUrls.map((run) => Promise.all(run.map(get))));
          cloths.splice(0, cloths.length, ...all);
        } else if (part === 16) await Promise.all([1, 2, 4].map(load));
        else {
          const i = part >> 1;
          await Promise.all(LEGS[i]!.map(async (p) => { if (!plates.has(p)) plates.set(p, await get(artUrl(p, true, tall))); }));
          dresses[i] ??= await points(DRESSES[i]!, signal);
          void still(i);
        }
        wake();
      })();
      jobs.set(part, job);
      job.catch(() => setTimeout(() => jobs.delete(part), 3000));
    }
    return job;
  };
  const has = (part: number): boolean => part === 8 ? cloths.length === film.runs.length
    : part === 16 ? dresses.every(Boolean) : LEGS[part >> 1]!.every((p) => plates.has(p)) && !!dresses[part >> 1];

  /** Where the ground of each place gets a round stone seat, as in the 3D film: its top, its side. */
  const SEAT: Partial<Record<PlaceId, readonly [string, string]>> = { courtyard: ['#9d9aa3', '#5d5663'], terraces: ['#d3cbb4', '#a5834f'], highland: ['#c3d2ee', '#8ea4cf'] };

  // ---------- one shot
  let scale = 1, cx = 0, cy = 0, dist = 5;
  function aim(s: FilmShot): void {
    const free = h - safeTop - safeBottom;
    // The points are few and the pictures are small, so the camera stays further away from the cloth than in the 3D film.
    scale = ((s.size < 1.05 ? s.size : 1.05 + (s.size - 1.05) * (w < h ? 0.9 : 0.72)) * free) / H;
    if (s.span > 0) scale = Math.min(scale, (s.room * w) / s.span);
    dist = h / (scale * 0.4987);
    cx = w * (0.5 + s.ax); cy = safeTop + free * (0.5 + s.ay);
  }

  function cover(img: Picture, s: FilmShot, dy: number): void {
    const over = 1.12 + s.bz * 0.09 + (2 * Math.abs(dy)) / h;
    const m = Math.max(w / img.width, h / img.height) * over, iw = img.width * m, ih = img.height * m;
    const room = (iw - w) / 2, x = Math.max(-room, Math.min(room, -s.bx * w * 0.14));
    paint!.drawImage(img, (w - iw) / 2 + x, (h - ih) / 2 + Math.max(-(ih - h) / 2, Math.min((ih - h) / 2, dy)), iw, ih);
  }

  /** The painting, the light, the cloths and the long threads. */
  function scenery(s: FilmShot): void {
    const c = paint!, a = plates.get(s.from), b = s.to ? plates.get(s.to) : undefined, dy = (cy - h / 2) * 0.85 + s.lift * h;
    c.fillStyle = '#17131f';
    c.fillRect(0, 0, w, h);
    if (a) cover(a, s, dy);
    if (b && s.mix > 0) {
      c.globalAlpha = smooth(0.15, 0.95, s.mix);
      cover(b, s, dy);
      c.globalAlpha = 0.6 * (1 - Math.abs(s.mix * 2 - 1));
      c.fillStyle = MIST[s.to!] ?? '#fff';
      c.fillRect(0, 0, w, h);
      c.globalAlpha = 1;
    }
    if (s.dim < 0.99) { c.globalAlpha = 1 - s.dim; c.fillStyle = '#0c0914'; c.fillRect(0, 0, w, h); c.globalAlpha = 1; }
    for (let i = 0; i < 3; i++) {
      const f = s.figures[i]!;
      real[i] = stills[i]!.length ? came[i]! * smooth(0.9, 0.995, f.form) * f.show : 0;
    }
    const seat = SEAT[s.to && s.mix > 0.5 ? s.to : s.from], y = cy + s.fy * scale;
    if (seat && s.props > 0.02) {
      // The seat grows from its middle, and the dress stands on it.
      const rx = 1.16 * scale * s.props, ry = rx * 0.155, thick = 0.1 * scale;
      c.fillStyle = seat[1];
      c.beginPath(); c.ellipse(cx, y + thick, rx, ry, 0, 0, Math.PI); c.lineTo(cx - rx, y); c.ellipse(cx, y, rx, ry, 0, Math.PI, 0, true); c.closePath(); c.fill();
      c.fillStyle = seat[0];
      c.beginPath(); c.ellipse(cx, y, rx, ry, 0, 0, Math.PI * 2); c.fill();
      // Two rings of joints, and stones between them.
      c.strokeStyle = seat[1]; c.globalAlpha = 0.5; c.lineWidth = Math.max(1, 0.006 * scale);
      c.beginPath(); c.ellipse(cx, y, rx * 0.86, ry * 0.86, 0, 0, Math.PI * 2);
      for (let i = 0; i < 28; i++) { const a = (i / 28) * Math.PI * 2, x = Math.cos(a), z = Math.sin(a); c.moveTo(cx + rx * 0.86 * x, y + ry * 0.86 * z); c.lineTo(cx + rx * 0.99 * x, y + ry * 0.99 * z); }
      c.stroke(); c.globalAlpha = 1;
      if (s.dim < 0.99) { c.globalAlpha = (1 - s.dim) * 0.8; c.fillStyle = '#0c0914'; c.beginPath(); c.ellipse(cx, y, rx + 1, ry + thick, 0, 0, Math.PI * 2); c.fill(); c.globalAlpha = 1; }
    }
    for (let i = 0; i < 3; i++) {
      const f = s.figures[i]!, on = f.show * smooth(0.6, 1, f.form);
      if (on < 0.02) continue;
      c.fillStyle = `rgb(10 8 16 / ${(0.36 * on).toFixed(3)})`;
      c.beginPath(); c.ellipse(cx + (f.x - s.fx) * scale, y, 0.34 * scale, 0.055 * scale, 0, 0, Math.PI * 2); c.fill();
    }
  }

  /** The named part of the dress, and the lower edge of each cloth, on the screen. */
  function pin(f: FilmFrame): void {
    const s = f.a, out = player.spots, m = f.mark;
    if (m.dress >= 0) {
      const yaw = real[m.dress]! > 0.5 ? 0 : s.figures[m.dress]!.yaw;
      out[0] = cx + (m.x * Math.cos(yaw) + m.z * Math.sin(yaw) + s.figures[m.dress]!.x - s.fx) * scale;
      out[1] = cy + (s.fy - m.y) * scale;
    }
    for (let i = 0; i < 3; i++) { out[i * 2 + 2] = cx + ((i - 1) * s.gap - s.fx) * scale; out[i * 2 + 3] = cy + (s.fy - 0.13) * scale; }
  }

  /** The real dresses. A detail in full size lies on the whole figure when the camera comes near. */
  function portraits(s: FilmShot): void {
    const c = paint!;
    for (let i = 0; i < 3; i++) {
      if (real[i]! < 0.01) continue;
      const ox = cx + (s.figures[i]!.x - s.fx) * scale, near = smooth(480, 620, scale * dpr);
      for (const { img, box, whole } of stills[i]!) {
        const alpha = real[i]! * (whole ? 1 : near);
        if (alpha < 0.01) continue;
        c.globalAlpha = alpha;
        c.drawImage(img, ox + box[0]! * scale, cy + (s.fy - box[1]! - box[3]!) * scale, box[2]! * scale, box[3]! * scale);
      }
    }
    c.globalAlpha = 1;
  }

  function hang(s: FilmShot): void {
    const c = paint!, lift = s.fray * s.fray * (3 - 2 * s.fray) * 1.7;
    const top = cy - (CLOTH.top - s.fy) * scale, cw = CLOTH.width * scale, ch = CLOTH.height * scale, edge = Math.max(2, cw * 0.026);
    c.fillStyle = '#5b3a24';
    c.fillRect(0, top - lift * scale - 0.03 * scale, w, 0.042 * scale);
    if (s.fray >= 0.995) return;
    for (let i = 0; i < cloths.length; i++) {
      const run = cloths[i]!, x = cx + ((i - 1) * s.gap - s.fx) * scale - cw / 2 + Math.sin(clock * 0.43 + i * 2) * 0.006 * scale;
      if (x > w || x + cw < 0) continue;
      const at = Math.min(run.length - 1, s.steps[i]!), from = Math.min(run.length - 2, Math.floor(at)), t = at - from;
      const one = run[from]!, two = run[from + 1]!;
      const rows = Math.min(72, Math.round(ch / 5)), rh = ch / rows;
      if (s.fray > 0) {
        // The cloth comes apart from the lower edge.
        for (let y = 0; y < rows; y++) {
          const own = hash(y + 91) * 0.5 + (1 - y / rows) * 0.42, go = smooth(own, own + 0.16, s.fray * 1.12);
          if (go >= 1) continue;
          c.drawImage(two, two.width * go, (y / rows) * two.height, two.width * (1 - go), two.height / rows, x + cw * go, top + y * rh, cw * (1 - go), rh * (1 - 0.5 * go));
        }
        continue;
      }
      c.fillStyle = HEM[i]!;
      c.fillRect(x, top, cw, ch);
      const ix = x + edge, iw = cw - 2 * edge, iy = top + edge, ih = ch - 2 * edge;
      c.drawImage(t > 0.999 ? two : one, ix, iy, iw, ih);
      if (t > 0.001 && t < 0.999) for (let y = 0; y < rows; y++) {
        // Each row of threads changes at its own moment. No picture is blended with another one.
        const go = clamp((t * 1.62 - hash(y + i * 31) * 0.62) * 1.04);
        if (go <= 0) continue;
        const left = y % 2 ? 1 - go : 0;
        c.drawImage(two, left * two.width, (y / rows) * two.height, go * two.width, two.height / rows, ix + left * iw, iy + (y / rows) * ih, iw * go, ih / rows + 0.6);
      }
    }
  }

  const SEGMENTS = 14;
  function threads(s: FilmShot): void {
    if (s.strands < 0.01 || s.gather > 0.99) return;
    const c = paint!, n = step > 1 ? 26 : 44, colors = YARN[s.dress];
    c.lineCap = 'round';
    for (let i = 0; i < n; i++) {
      const a = hash(i + 1), b = hash(i + 41), d = hash(i + 83), e = hash(i + 127), own = clamp(s.gather * 1.45 - 0.45 * e), m = smooth(0, 0.7, own);
      const travel = (b + clock * (0.006 + 0.012 * d)) % 1, near = 1 + e * e * 1.6;
      const alpha = s.strands * (1 - smooth(0.78, 1, own)) * (m + (1 - m) * smooth(0, 0.06, travel) * (1 - smooth(0.94, 1, travel))) * (near > 1.9 ? 0.4 : 0.9);
      if (alpha < 0.02) continue;
      const lx = (travel * 1.5 - 0.25) * w, ly = safeTop + hash(i + 211) * (h - safeTop - safeBottom), l = (0.24 + 0.34 * d) * w * near, tilt = (a - 0.5) * 1.5;
      c.beginPath();
      for (let j = 0; j <= SEGMENTS; j++) {
        const q = j / SEGMENTS - 0.5, turn = a * 6.283 + q * 3.2 + clock * 0.25 + own * 3.4;
        const r = (0.8 + (0.2 - 0.8) * smooth(0.35, 0.95, own)) * scale;
        const x0 = lx + q * l * Math.cos(tilt), y0 = ly + q * l * Math.sin(tilt) + 0.1 * l * Math.sin(q * 5 + a * 6.28 + clock * 0.31) + 0.035 * l * Math.sin(q * 13 + a * 19 - clock * 0.23);
        const x1 = cx + r * Math.sin(turn), y1 = cy + (s.fy - (0.1 + 1.2 * hash(i + 7) + q * (1.15 - 0.55 * own))) * scale;
        const x = x0 + (x1 - x0) * m, y = y0 + (y1 - y0) * m;
        if (j) c.lineTo(x, y); else c.moveTo(x, y);
      }
      c.globalAlpha = alpha;
      c.strokeStyle = colors[a < 0.42 ? 0 : a < 0.74 ? 1 : 2]!;
      c.lineWidth = Math.max(1.1, 0.008 * scale * near);
      c.stroke();
    }
    c.globalAlpha = 1;
  }

  /** The points of the dresses, with a depth for each pixel. Rows above `cut` belong to the old scene. */
  function figures(s: FilmShot, first: number, end: number): void {
    const px = scale * k, ox = cx * k, oy = cy * k, eye = dist;
    for (let d = 0; d < 3; d++) {
      const f = s.figures[d]!, data = dresses[d];
      if (!data || f.show < 0.02 || real[d]! > 0.99) continue;
      const t = clamp(f.form / 0.86), loose0 = f.form < 0.98, { raw, rgb, min, range, n } = data;
      const yaw = (f.yaw + Math.sin(clock * 0.22) * 0.04) * smooth(0.5, 0.9, f.form), cos = Math.cos(yaw), sin = Math.sin(yaw);
      // Stitches must close the cloth: their size follows the distance between two points.
      const keep = 1 - real[d]!;
      const rest = Math.max(0.75, 0.0114 * px * Math.sqrt(step)), flat = 1 / 65535;
      for (let i = 0; i < n; i += step) {
        const base = i * STATES * 4, y7 = raw[base + 29]! * flat;
        const own = clamp(t * (1.32 - 0.32 * smooth(0, 0.55, y7))), at = own * 7, a = Math.min(6, at | 0), m = at - a, p = base + a * 4, q = p + 4;
        const seed = (i * 0.61803398875) % 1;
        if (seed > keep) continue;
        const loose = loose0 ? 1 - smooth(0.35, 0.95, own) : 0;
        let x = min[0]! + (raw[p]! + (raw[q]! - raw[p]!) * m) * flat * range[0]!;
        let y = min[1]! + (raw[p + 1]! + (raw[q + 1]! - raw[p + 1]!) * m) * flat * range[1]!;
        let z = min[2]! + (raw[p + 2]! + (raw[q + 2]! - raw[p + 2]!) * m) * flat * range[2]!;
        if (loose > 0) {
          const o = seed * 6.2831, g = 0.11 * loose, spread = 1 + s.spread * loose;
          x = (x + g * (Math.sin(clock * 0.21 + o * 7) + Math.sin(clock * 0.13 + o * 3))) * spread;
          y += g * Math.sin(clock * 0.17 + o * 5); y += (y - 0.9) * s.spread * 0.45 * loose;
          z = (z + g * Math.cos(clock * 0.19 + o * 9)) * spread;
          // Loose threads need air between them.
          if (seed > f.show * (1 - 0.55 * loose)) continue;
        }
        const rx = x * cos + z * sin + f.x - s.fx, rz = z * cos - x * sin, pers = eye / Math.max(0.3, eye - rz);
        const sx = ox + rx * px * pers, sy = oy - (y - s.fy) * px * pers;
        const r = loose > 0.02 ? Math.max(0.6, rest * (1 - loose) + (0.7 + seed) * loose) : rest;
        const x0 = Math.max(0, Math.round(sx - r)), x1 = Math.min(pw, Math.round(sx + r) || 1), y0 = Math.max(first, Math.round(sy - r)), y1 = Math.min(end, Math.round(sy + r));
        if (x0 >= x1 || y0 >= y1) continue;
        const col = (i * STATES + a) * 3, light = 0.86 + 0.22 * seed + (rz > 0 ? 0.03 : -0.1);
        const red = Math.min(255, (rgb[col]! + (rgb[col + 3]! - rgb[col]!) * m) * light), green = Math.min(255, (rgb[col + 1]! + (rgb[col + 4]! - rgb[col + 1]!) * m) * light), blue = Math.min(255, (rgb[col + 2]! + (rgb[col + 5]! - rgb[col + 2]!) * m) * light);
        const bright = 0xff000000 | (blue << 16) | (green << 8) | red, shade = 0xff000000 | ((blue * 0.78) << 16) | ((green * 0.78) << 8) | (red * 0.78);
        for (let yy = y0; yy < y1; yy++) {
          const row = yy * pw, color = yy === y1 - 1 && y1 - y0 > 2 ? shade : bright;
          for (let xx = x0; xx < x1; xx++) if (rz > depth[row + xx]!) { depth[row + xx] = rz; pixels[row + xx] = color >>> 0; }
        }
      }
    }
  }

  function band(edge: number, scene: number, half: number): void {
    const c = paint!, y = (1 - edge) * h, bh = half * 2 * h, top = y - bh / 2, cell = Math.max(5, Math.round(h * 0.0125));
    if (top > h || top + bh < 0) return;
    const [warp, weft] = BAND[scene]!;
    c.fillStyle = warp;
    c.fillRect(0, top + cell, w, bh - 2 * cell);
    const rows = Math.round(bh / cell);
    for (let r = 0; r < rows; r++) {
      const ends = r === 0 || r === rows - 1;
      c.fillStyle = r % 7 === 3 ? '#f2c230' : weft;
      for (let x = (r % 2) * cell; x < w; x += cell * 2) c.fillRect(x, top + r * cell + (ends ? cell * 0.4 * hash(x + r) : 0), cell - 1, cell - 1);
    }
    c.fillStyle = '#f2c230';
    for (let x = cell * 4; x < w; x += cell * 24) for (let r = 1; r < rows - 1; r++) c.fillRect(x + (r % 2) * cell, top + r * cell, cell - 1, cell - 1);
  }

  function draw(f: FilmFrame): void {
    const c = paint!, half = 0.075, edge = f.weave > 0 ? f.weave * (1 + 2 * half) - half : 0, cut = Math.round((1 - clamp(edge)) * ph);
    pixels.fill(0); depth.fill(-9);
    aim(f.a);
    scenery(f.a);
    pin(f);
    if (f.a.cloth > 0 && cloths.length) hang(f.a);
    portraits(f.a); threads(f.a);
    figures(f.a, 0, cut);
    if (edge > 0) {
      c.save();
      c.beginPath(); c.rect(0, (1 - edge) * h, w, h); c.clip();
      aim(f.b);
      scenery(f.b);
      if (f.b.cloth > 0 && cloths.length) hang(f.b);
      portraits(f.b); threads(f.b);
      c.restore();
      figures(f.b, cut, ph);
    }
    if (f.weave > 0) {
      band(edge, f.a.scene, half);
      // The points lie above the painting, so the band clears its own strip.
      const a = Math.max(0, Math.floor((1 - edge - half) * ph)), b = Math.min(ph, Math.ceil((1 - edge + half) * ph));
      if (b > a) pixels.fill(0, a * pw, b * pw);
    }
    ink!.putImageData(image, 0, 0);
  }

  // ---------- size and time
  function resize(): void {
    w = Math.max(1, slot.clientWidth); h = Math.max(1, slot.clientHeight);
    dpr = Math.min(devicePixelRatio || 1, 1.5, (step > 1 ? 900 : 1280) / Math.max(w, h));
    back.width = Math.round(w * dpr); back.height = Math.round(h * dpr);
    paint!.setTransform(dpr, 0, 0, dpr, 0, 0);
    k = Math.min(1, size / Math.max(w, h));
    pw = front.width = Math.round(w * k); ph = front.height = Math.round(h * k);
    image = ink!.createImageData(pw, ph);
    pixels = new Uint32Array(image.data.buffer);
    depth = new Float32Array(pw * ph);
    safeTop = document.querySelector<HTMLElement>('.site-head')?.offsetHeight ?? 0;
    safeBottom = wordRoom(w, h, safeTop, document.querySelector<HTMLElement>('[data-film-bar]')?.offsetHeight ?? 0);
  }
  /** The only place that asks for a frame. */
  function schedule(): void { if (!raf && ready && !signal.aborted && !document.hidden) raf = requestAnimationFrame(tick); }
  function wake(): void {
    dirty = 2;
    if (!raf) last = 0;
    schedule();
  }
  /** A new size empties the canvas, so it waits for the frame that fills it again. */
  function remeasure(): void { resized = true; wake(); }
  function tick(now: number): void {
    raf = 0;
    if (document.hidden || signal.aborted) return;
    const gap = last ? now - last : pace;
    if (gap < pace - 4) { schedule(); return; }
    last = now;
    const started = performance.now(), dt = Math.min(0.12, gap / 1000);
    if (player.playing) { clock += dt; dirty = 2; }
    for (let i = 0; i < 3; i++) if (stills[i]!.length && came[i]! < 1) { came[i] = player.playing ? Math.min(1, came[i]! + dt * 2) : 1; dirty = 2; }
    try {
      const f = player.frame(dt);
      if (signal.aborted) return;
      if (resized) { resized = false; resize(); }
      draw(f);
    } catch { fail(); return; }
    player.drawn();
    lighten(performance.now() - started);
    if (--dirty > 0) schedule();
  }
  /** Slow frames: a smaller picture first, then half of the points, then fewer frames. */
  function lighten(ms: number): void {
    cost += (ms - cost) * 0.1;
    if (cost < 26) { slow = 0; return; }
    if (++slow < 30) return;
    slow = 0; cost = 0;
    if (size > 480) size = 480; else if (step === 1) step = 2; else if (pace < 41) pace = 41; else return;
    remeasure();
  }

  addEventListener('resize', remeasure, { signal });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) { cancelAnimationFrame(raf); raf = 0; last = 0; } else { wake(); void more(); }
  }, { signal });
  const sizes = new ResizeObserver(remeasure);
  sizes.observe(slot);
  for (const el of document.querySelectorAll('.site-head, [data-film-bar]')) sizes.observe(el);
  player.attach({ has, want: (part) => { void load(part).catch(() => {}); }, wake: () => { wake(); void more(); }, setClock: (s) => { clock = s; } });

  let going = false;
  /** The first place comes at once. The next parts come one after the other while the film plays. */
  async function more(): Promise<void> {
    if (going || !ready) return;
    going = true;
    for (const part of [1, 2, 4, 8, 16]) {
      if (!player.playing || document.hidden || signal.aborted) break;
      for (let i = 0; i < 3 && !has(part) && !signal.aborted; i++) await load(part).catch(() => new Promise((done) => setTimeout(done, 3200)));
    }
    going = false;
  }
  picture(artUrl('courtyard', true, tall), signal).then((img) => {
    plates.set('courtyard', img);
    ready = true;
    wake();
    void more();
  }, fail);
}
