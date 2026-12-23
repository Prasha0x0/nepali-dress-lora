import {
  clothSize, makeMotif, maxRank, motifRow, motifSize, numberCounts,
  patternNames, product, truncatedSvd,
} from './svd.ts';
import type { Pattern, Term } from './svd.ts';

interface Sample {
  channels: Float64Array[];
  terms: Term[][];
}

// Cache completed results. Yield to paint and input during the first visit to
// each pattern. A superseded calculation stops at the next slice boundary.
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
  return { channels, terms };
}

function paint(ctx: CanvasRenderingContext2D, pattern: Pattern, channels: Float64Array[], signed = false): void {
  const frame = ctx.createImageData(clothSize, clothSize);
  for (let y = 0; y < clothSize; y++) {
    const row = motifRow(pattern, y) * motifSize;
    for (let x = 0; x < clothSize; x++) {
      const offset = (y * clothSize + x) * 4;
      const source = row + x % motifSize;
      for (let c = 0; c < 3; c++) {
        const value = channels[c]![source]!;
        frame.data[offset + c] = signed ? 128 + value / 2 : value;
      }
      frame.data[offset + 3] = 255;
    }
  }
  ctx.putImageData(frame, 0, 0);
}

export function mount(root: HTMLElement): void {
  const controls = root.querySelector<HTMLElement>('[data-cloth-controls]')!;
  if (!controls.hidden) return;
  const choice = root.querySelector<HTMLSelectElement>('[data-pattern]')!;
  const rank = root.querySelector<HTMLInputElement>('[data-rank]')!;
  const status = root.querySelector<HTMLElement>('[data-cloth-status]')!;
  const swatches = root.querySelector<HTMLElement>('[data-swatches]')!;
  const worked = root.querySelector<HTMLElement>('[data-worked]')!;
  const count = root.querySelector<HTMLElement>('[data-count]')!;
  const label = root.querySelector<HTMLElement>('[data-rank-label]')!;
  const sumCaption = root.querySelector<HTMLElement>('[data-sum-caption]')!;
  const termCaption = root.querySelector<HTMLElement>('[data-term-caption]')!;
  const context = (key: string) => root.querySelector<HTMLCanvasElement>(`[data-${key}]`)!.getContext('2d');
  const original = context('original'), rebuilt = context('rebuild'), single = context('product');
  if (!original || !rebuilt || !single) {
    status.textContent = 'The cloth preview is unavailable in this browser.';
    return;
  }
  const cache = new Map<Pattern, Sample>();
  const number = new Intl.NumberFormat('en');
  let selected: Pattern = 'hem';
  let version = 0;
  let animation = 0;

  function draw(): void {
    animation = 0;
    const sample = cache.get(selected);
    if (!sample) return;
    const r = rank.valueAsNumber;
    const sums: Float64Array[] = [], products: Float64Array[] = [];
    for (const terms of sample.terms) {
      const sum = new Float64Array(motifSize ** 2);
      const last = new Float64Array(sum.length);
      for (let y = 0; y < motifSize; y++) {
        for (let x = 0; x < motifSize; x++) {
          const i = y * motifSize + x;
          let value = 0;
          for (let k = 0; k < Math.min(r, terms.length); k++) value += product(terms[k], y, x);
          sum[i] = value;
          last[i] = product(terms[r - 1], y, x);
        }
      }
      sums.push(sum);
      products.push(last);
    }
    paint(rebuilt!, selected, sums);
    paint(single!, selected, products, true);
    sumCaption.textContent = `Rebuilt at rank ${r}`;
    termCaption.textContent = `Product ${r} alone`;
    const { kept, full } = numberCounts(r);
    count.textContent = `Rank ${r} keeps ${number.format(kept)} numbers in full-length strips and strengths, out of ${number.format(full)} colour values in the original.`;
    swatches.hidden = false;
  }

  async function select(): Promise<void> {
    const ticket = ++version;
    selected = choice.value as Pattern;
    const pattern = selected;
    swatches.hidden = true;
    count.textContent = '';
    let sample = cache.get(pattern);
    if (!sample) {
      status.textContent = `Finding the products for ${patternNames[pattern]}…`;
      sample = await prepare(pattern, () => version === ticket);
      if (!sample || version !== ticket) return;
      cache.set(pattern, sample);
    }
    paint(original!, pattern, sample.channels);
    if (animation) cancelAnimationFrame(animation);
    draw();
    status.textContent = `${patternNames[pattern]} is ready.`;
    worked.hidden = true;
  }

  choice.addEventListener('change', () => void select());
  rank.addEventListener('input', () => {
    label.textContent = rank.value;
    if (!animation) animation = requestAnimationFrame(draw);
  });
  controls.hidden = false;
  void select();
}
