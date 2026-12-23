import { clothSize, makeMotif, maxRank, motifSize, numberCounts, patternNames, stripLimit, truncatedSvd } from './svd.ts';
import type { Pattern, Term } from './svd.ts';
import { motifColour, rebuild, stripColour, weave } from './cloth-draw.ts';

interface Sample { whole: Float32Array; terms: Term[][] }

// Results stay in a cache. The first visit to a pattern gives the browser time to paint, and a calculation
// that is no longer needed stops at the next slice.
async function prepare(pattern: Pattern, current: () => boolean): Promise<Sample | undefined> {
  const channels = makeMotif(pattern);
  const terms: Term[][] = [];
  let deadline = performance.now() + 3;
  for (const channel of channels) {
    const job = truncatedSvd(channel, motifSize, motifSize, maxRank);
    let step = job.next();
    while (!step.done) {
      if (performance.now() >= deadline) {
        await new Promise<void>(resolve => setTimeout(resolve, 0));
        if (!current()) return;
        deadline = performance.now() + 3;
      }
      step = job.next();
    }
    terms.push(step.value);
  }
  return { whole: Float32Array.from(channels.flatMap(channel => Array.from(channel))), terms };
}

const cell = 8;
const span = clothSize * cell;
const depth = stripLimit * cell;

export function mount(root: HTMLElement): void {
  const find = <T extends HTMLElement>(selector: string) => root.querySelector<T>(selector)!;
  const controls = find('[data-cloth-controls]');
  if (!controls.hidden) return;
  const choice = find<HTMLSelectElement>('[data-pattern]');
  const rank = find<HTMLInputElement>('[data-rank]');
  const more = find<HTMLButtonElement>('[data-more]');
  const less = find<HTMLButtonElement>('[data-less]');
  const hold = find<HTMLButtonElement>('[data-hold]');
  const status = find('[data-cloth-status]');
  const cloth = find<HTMLCanvasElement>('[data-cloth]');
  const context = (canvas: HTMLCanvasElement) => {
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('No 2D canvas');
    return ctx;
  };
  const ctx = context(cloth), across = context(find('[data-across]')), down = context(find('[data-down]'));
  const woven = ctx.createImageData(span, span);
  const next = document.createElement('canvas');
  next.width = next.height = span;
  const nextCtx = context(next);
  const cache = new Map<Pattern, Sample>();
  const number = new Intl.NumberFormat('en');
  let selected: Pattern = 'weave';
  let version = 0;
  let animation = 0;
  let shownRank = 0;

  function strips(sample: Sample, r: number): void {
    const rows = across.createImageData(span, depth), cols = down.createImageData(depth, span);
    for (let k = 0; k < r; k++) {
      // The first strip lies next to the cloth. A gap of one pixel keeps the threads apart.
      const at = (stripLimit - 1 - k) * cell;
      for (const [side, picture] of [['across', rows], ['down', cols]] as const) {
        const colour = stripColour(selected, sample.terms, k, side);
        for (let i = 0; i < span; i++) {
          const place = Math.floor(i / cell);
          const twist = .82 + .18 * Math.cos((i % cell - 3.5) / 3.5 * 1.3);
          const c = [colour(place, 0), colour(place, 1), colour(place, 2)];
          for (let j = 0; j < cell - 1; j++) {
            const light = twist * (.62 + .46 * Math.sin((j + .5) / (cell - 1) * Math.PI));
            const pixel = (side === 'across' ? (at + j) * span + i : i * depth + at + j) * 4;
            picture.data[pixel] = c[0]! * light;
            picture.data[pixel + 1] = c[1]! * light;
            picture.data[pixel + 2] = c[2]! * light;
            picture.data[pixel + 3] = 255;
          }
        }
      }
    }
    across.putImageData(rows, 0, 0);
    down.putImageData(cols, 0, 0);
  }

  /** The new cloth grows along the diagonal from the corner where the strips meet. */
  function reveal(moving: boolean): void {
    cancelAnimationFrame(animation);
    if (!moving) { ctx.drawImage(next, 0, 0); return; }
    let start = 0;
    const tick = (now: number) => {
      start ||= now;
      const share = Math.min(1, (now - start) / 650);
      const edge = 2 * span * (1 - (1 - share) ** 2);
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(0, 0); ctx.lineTo(edge, 0); ctx.lineTo(0, edge); ctx.closePath();
      ctx.clip();
      ctx.drawImage(next, 0, 0);
      ctx.restore();
      if (share < 1) animation = requestAnimationFrame(tick);
    };
    animation = requestAnimationFrame(tick);
  }

  function draw(moving: boolean): void {
    const sample = cache.get(selected);
    if (!sample) return;
    const r = rank.valueAsNumber;
    // An earlier change that still moves is complete before the next one starts.
    if (shownRank) ctx.drawImage(next, 0, 0);
    weave(woven.data, clothSize, clothSize, cell, motifColour(selected, rebuild(sample.terms, r)));
    nextCtx.putImageData(woven, 0, 0);
    strips(sample, r);
    reveal(moving && shownRank > 0 && !document.documentElement.hasAttribute('data-still'));
    shownRank = r;
    cloth.setAttribute('aria-label', `${patternNames[selected]}, woven from ${r} ${r === 1 ? 'thread' : 'threads'} each way`);
    find('[data-rank-label]').textContent = String(r);
    find('[data-rank-large]').textContent = String(r);
    find('[data-rank-word]').textContent = r === 1 ? 'thread each way' : 'threads each way';
    const { kept, full } = numberCounts(r);
    const places: Record<string, string> = { r: String(r), kept: number.format(kept), full: number.format(full) };
    find('[data-count]').textContent = controls.dataset.countText!.replace(/\{(\w+)\}/g, (all, key: string) => places[key] ?? all);
    find('[data-kept]').style.width = `${100 * kept / full}%`;
    more.disabled = r === stripLimit;
    less.disabled = r === 1;
  }

  async function select(): Promise<void> {
    const ticket = ++version;
    selected = choice.value as Pattern;
    const pattern = selected;
    if (!cache.has(pattern)) {
      status.textContent = `Finding the products for ${patternNames[pattern]}…`;
      const sample = await prepare(pattern, () => version === ticket);
      if (!sample || version !== ticket) return;
      cache.set(pattern, sample);
    }
    status.textContent = '';
    draw(true);
  }

  function original(on: boolean): void {
    const sample = cache.get(selected);
    if (!sample || (hold.getAttribute('aria-pressed') === 'true') === on) return;
    hold.setAttribute('aria-pressed', String(on));
    cancelAnimationFrame(animation);
    if (on) {
      weave(woven.data, clothSize, clothSize, cell, motifColour(selected, sample.whole));
      ctx.putImageData(woven, 0, 0);
    } else ctx.drawImage(next, 0, 0);
  }

  choice.addEventListener('change', () => void select());
  rank.addEventListener('input', () => draw(false));
  const step = (by: number) => { rank.valueAsNumber += by; draw(true); };
  more.addEventListener('click', () => step(1));
  less.addEventListener('click', () => step(-1));
  hold.addEventListener('pointerdown', () => original(true));
  for (const end of ['pointerup', 'pointerleave', 'pointercancel', 'blur']) hold.addEventListener(end, () => original(false));
  hold.addEventListener('contextmenu', event => event.preventDefault());
  hold.addEventListener('keydown', event => {
    if (event.key === ' ' || event.key === 'Enter') { event.preventDefault(); original(true); }
  });
  hold.addEventListener('keyup', () => original(false));
  controls.hidden = false;
  void select();
}
