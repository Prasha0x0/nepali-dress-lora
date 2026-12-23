// Paints the light film in a worker, so that a slow processor still has time for the page.
import type { FilmFrame } from './film-timeline';
import { createPainter, type Layout, type Painter } from './lite-painter';

export type ToWorker =
  | { do: 'start'; back: OffscreenCanvas; front: OffscreenCanvas; tall: boolean }
  | { do: 'layout'; layout: Layout }
  | { do: 'load'; part: number }
  | { do: 'draw'; frame: FilmFrame; clock: number; dt: number; playing: boolean }
  | { do: 'stop' };
export type FromWorker =
  | { is: 'ready' }
  | { is: 'failed' }
  | { is: 'parts'; parts: number }
  | { is: 'loaded'; part: number; ok: boolean }
  | { is: 'drawn'; spots: Float32Array; busy: boolean; pace: number };

const scope = self as unknown as { onmessage: ((e: MessageEvent<ToWorker>) => void) | null; postMessage(m: FromWorker): void; close(): void };
let painter: Painter | undefined, layout: Layout | undefined;

const tell = () => {
  let parts = 0;
  for (const p of [1, 2, 4, 8, 16]) if (painter?.has(p)) parts |= p;
  scope.postMessage({ is: 'parts', parts });
};
scope.onmessage = ({ data }) => {
  switch (data.do) {
    case 'start':
      createPainter(data.back, data.front, data.tall, tell).then((p) => {
        painter = p;
        if (layout) p.layout(layout);
        scope.postMessage({ is: 'ready' });
      }).catch(() => scope.postMessage({ is: 'failed' }));
      break;
    case 'layout': layout = data.layout; painter?.layout(layout); break;
    case 'load': {
      const { part } = data;
      painter?.load(part).then(() => scope.postMessage({ is: 'loaded', part, ok: true }), () => scope.postMessage({ is: 'loaded', part, ok: false }));
      break;
    }
    case 'draw':
      try { scope.postMessage({ is: 'drawn', ...painter!.draw(data.frame, data.clock, data.dt, data.playing) }); } catch { scope.postMessage({ is: 'failed' }); }
      break;
    case 'stop': painter?.stop(); scope.close(); break;
  }
};
