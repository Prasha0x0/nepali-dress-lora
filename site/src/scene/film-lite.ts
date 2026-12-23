// The film without a graphics card: the clock and the layout. The painting is in lite-painter.ts. It runs in a worker,
// or on the page in a browser that cannot give a canvas to a worker.
import type { Film } from '../scripts/film';
import { wordRoom, type FilmFrame } from './film-timeline';
import type { Drawn, Layout } from './lite-painter';
import type { FromWorker, ToWorker } from './lite-worker';

interface Brush {
  layout(l: Layout): void;
  has(part: number): boolean;
  load(part: number): Promise<void>;
  draw(f: FilmFrame, clock: number, dt: number, playing: boolean): void;
  stop(): void;
}
interface Calls { tall: boolean; changed(): void; drawn(d: Drawn): void; failed(): void }

const canvases = (slot: HTMLElement) => {
  const back = document.createElement('canvas'), front = document.createElement('canvas');
  slot.replaceChildren(back, front);
  return [back, front] as const;
};

function inWorker(slot: HTMLElement, calls: Calls): Promise<Brush> {
  return new Promise((done, lost) => {
    const [a, b] = canvases(slot), back = a.transferControlToOffscreen(), front = b.transferControlToOffscreen();
    const worker = new Worker(new URL('./lite-worker.ts', import.meta.url), { type: 'module' });
    const send = (m: ToWorker, move: Transferable[] = []) => worker.postMessage(m, move);
    const loads = new Map<number, { promise: Promise<void>; done(): void; lost(e: Error): void }>();
    let parts = 0, ready = false;
    const fail = () => { worker.terminate(); if (ready) calls.failed(); else lost(new Error('The worker cannot paint')); };
    worker.onerror = fail;
    worker.onmessage = ({ data }: MessageEvent<FromWorker>) => {
      if (data.is === 'drawn') calls.drawn(data);
      else if (data.is === 'parts') { parts = data.parts; calls.changed(); }
      else if (data.is === 'loaded') {
        const job = loads.get(data.part);
        loads.delete(data.part);
        if (data.ok) job?.done(); else job?.lost(new Error('This part did not come'));
      } else if (data.is === 'failed') fail();
      else {
        ready = true;
        done({
          layout: (layout) => send({ do: 'layout', layout }),
          has: (part) => !!(parts & part),
          load(part) {
            let job = loads.get(part);
            if (!job) {
              let ok = () => {}, bad = (_: Error) => {};
              const promise = new Promise<void>((y, n) => { ok = y; bad = n; });
              loads.set(part, job = { promise, done: ok, lost: bad });
              send({ do: 'load', part });
            }
            return job.promise;
          },
          draw: (frame, clock, dt, playing) => send({ do: 'draw', frame, clock, dt, playing }),
          stop: () => worker.terminate(),
        });
      }
    };
    send({ do: 'start', back, front, tall: calls.tall }, [back, front]);
  });
}

async function onPage(slot: HTMLElement, calls: Calls): Promise<Brush> {
  const [back, front] = canvases(slot), { createPainter } = await import('./lite-painter');
  const p = await createPainter(back, front, calls.tall, calls.changed);
  return { ...p, draw(...args) { calls.drawn(p.draw(...args)); } };
}

export async function startLite(slot: HTMLElement, player: Film): Promise<void> {
  /** Ends the listeners and the clock of this film. */
  const end = new AbortController(), { signal } = end;
  let brush: Brush | undefined, clock = 0, last = 0, raf = 0, dirty = 2, pace = 1000 / 30, painting = false, going = false;

  const fail = () => {
    if (signal.aborted) return;
    end.abort();
    cancelAnimationFrame(raf);
    sizes.disconnect();
    brush?.stop();
    slot.replaceChildren();
    player.fail();
  };
  /** The only place that asks for a frame. */
  const schedule = () => { if (!raf && brush && !painting && !signal.aborted && !document.hidden) raf = requestAnimationFrame(tick); };
  const wake = () => {
    dirty = 2;
    if (!raf && !painting) last = 0;
    schedule();
  };
  function tick(now: number): void {
    raf = 0;
    if (document.hidden || signal.aborted) return;
    const gap = last ? now - last : pace;
    if (gap < pace - 4) { schedule(); return; }
    last = now;
    const dt = Math.min(0.12, gap / 1000);
    if (player.playing) { clock += dt; dirty = 2; }
    painting = true;
    try { const f = player.frame(dt); if (!signal.aborted) brush!.draw(f, clock, dt, player.playing); } catch { fail(); }
  }
  const calls: Calls = {
    // The first layout decides which paintings come, as in the 3D film.
    tall: innerWidth < innerHeight * 0.9,
    changed: wake,
    failed: fail,
    drawn(d) {
      painting = false;
      if (signal.aborted) return;
      player.spots.set(d.spots);
      player.drawn();
      pace = d.pace;
      if (d.busy) dirty = 2;
      if (--dirty > 0) schedule();
    },
  };

  const measure = () => {
    const w = Math.max(1, slot.clientWidth), h = Math.max(1, slot.clientHeight);
    const top = document.querySelector<HTMLElement>('.site-head')?.offsetHeight ?? 0, bar = document.querySelector<HTMLElement>('[data-film-bar]')?.offsetHeight ?? 0;
    brush?.layout({ w, h, ratio: devicePixelRatio || 1, top, bottom: wordRoom(w, h, top, bar) });
    wake();
  };
  // It reports each element once at the start, after the layout of the page. So it needs no layout of its own.
  const sizes = new ResizeObserver(measure);

  /** The next parts come one after the other while the film plays. */
  async function more(): Promise<void> {
    if (going || !brush) return;
    going = true;
    for (const part of [1, 2, 4, 8, 16]) {
      if (!player.playing || document.hidden || signal.aborted) break;
      for (let i = 0; i < 3 && !brush.has(part) && !signal.aborted; i++) await brush.load(part).catch(() => new Promise((done) => setTimeout(done, 3200)));
    }
    going = false;
  }

  const free = 'OffscreenCanvas' in window && 'transferControlToOffscreen' in HTMLCanvasElement.prototype && 'Worker' in window;
  try {
    brush = await (free ? inWorker(slot, calls).catch(() => onPage(slot, calls)) : onPage(slot, calls));
  } catch { fail(); return; }
  addEventListener('resize', measure, { signal });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) { cancelAnimationFrame(raf); raf = 0; last = 0; } else { wake(); void more(); }
  }, { signal });
  sizes.observe(slot);
  for (const el of document.querySelectorAll('.site-head, [data-film-bar]')) sizes.observe(el);
  player.attach({ has: (part) => brush!.has(part), want: (part) => { void brush!.load(part).catch(() => {}); }, wake: () => { wake(); void more(); }, setClock: (s) => { clock = s; } });
  measure();
  void more();
}
