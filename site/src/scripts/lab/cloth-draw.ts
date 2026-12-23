// Draws values as woven cloth. The browser and the build use the same threads.
import { clothSize, motifRow, motifSize, product, type Pattern, type Term } from './svd.ts';

export type Colour = (col: number, row: number, channel: number) => number;

/** Light on a plain weave: the yarn on top is round, and it dips where it goes under. */
function yarnLight(cell: number): Float32Array {
  const light = new Float32Array(cell * cell * 2);
  for (let over = 0; over < 2; over++) for (let y = 0; y < cell; y++) for (let x = 0; x < cell; x++) {
    const across = ((over ? x : y) + .5) / cell * 2 - 1;
    const along = ((over ? y : x) + .5) / cell * 2 - 1;
    const round = Math.sqrt(Math.max(0, 1 - across * across * .92));
    const dip = 1 - .26 * along ** 4;
    light[(over * cell + y) * cell + x] = (.5 + .6 * round) * dip * (over ? 1 : .94);
  }
  return light;
}
const lights = new Map<number, Float32Array>();

/** Fills RGBA pixels with `cols` by `rows` crossings of `cell` pixels. */
export function weave(data: Uint8ClampedArray, cols: number, rows: number, cell: number, colour: Colour): void {
  let light = lights.get(cell);
  if (!light) lights.set(cell, light = yarnLight(cell));
  const width = cols * cell;
  for (let row = 0; row < rows; row++) for (let col = 0; col < cols; col++) {
    const r = colour(col, row, 0), g = colour(col, row, 1), b = colour(col, row, 2);
    const over = (col + row) % 2 ? cell : 0;
    for (let y = 0; y < cell; y++) {
      let at = ((row * cell + y) * width + col * cell) * 4;
      let from = (over + y) * cell;
      for (let x = 0; x < cell; x++, at += 4) {
        const l = light[from++]!;
        data[at] = r * l; data[at + 1] = g * l; data[at + 2] = b * l; data[at + 3] = 255;
      }
    }
  }
}

/** The sum of the first `rank` products for each colour of the small motif. */
export function rebuild(terms: readonly Term[][], rank: number): Float32Array {
  const sum = new Float32Array(3 * motifSize ** 2);
  terms.forEach((channel, c) => {
    for (let k = 0; k < Math.min(rank, channel.length); k++) {
      for (let y = 0; y < motifSize; y++) for (let x = 0; x < motifSize; x++) {
        sum[c * motifSize ** 2 + y * motifSize + x]! += product(channel[k], y, x);
      }
    }
  });
  return sum;
}

export const motifColour = (pattern: Pattern, values: ArrayLike<number>): Colour => (col, row, channel) =>
  values[channel * motifSize ** 2 + motifRow(pattern, row) * motifSize + col % motifSize]!;

/**
 * The colour of strip k at one place. A strip holds positive and negative numbers for red, green and blue.
 * Grey is zero. The largest number of the strip gets the strongest colour.
 */
export function stripColour(pattern: Pattern, terms: readonly Term[][], k: number, side: 'down' | 'across') {
  const vectors = terms.map(channel => {
    const term = channel[k];
    if (!term) return null;
    const own = side === 'down' ? term.vertical : term.horizontal;
    const lead = term.vertical.reduce((a, b) => (Math.abs(b) > Math.abs(a) + 1e-9 ? b : a), 0);
    return { own, sign: lead < 0 ? -1 : 1, strength: term.strength };
  });
  const most = Math.max(1e-9, ...vectors.map(v => (v ? v.strength * Math.max(...Array.from(v.own, Math.abs)) : 0)));
  return (place: number, channel: number): number => {
    const v = vectors[channel];
    if (!v) return 128;
    const at = side === 'down' ? motifRow(pattern, place) : place % motifSize;
    return 128 + 112 * v.sign * v.strength * v.own[at]! / most;
  };
}
export { clothSize };
