export const clothSize = 96;
export const motifSize = 32;
export const maxRank = motifSize;
/** The strips that the loom of the page has room for. Each pattern is complete at this rank. */
export const stripLimit = 16;
export const patternNames = {
  hem: 'Haku Patasi hem',
  weave: 'Dhaka-like weave',
  apron: 'Striped pangden',
} as const;
export type Pattern = keyof typeof patternNames;

export interface Term {
  strength: number;
  vertical: Float64Array;
  horizontal: Float64Array;
}

// A one-sided Jacobi SVD. Rotate pairs of columns until their dot products
// vanish. Applying the same rotations to I gives the right singular vectors.
// Yield after each column pair so the caller can schedule short work slices.
export function* truncatedSvd(
  matrix: Float64Array, rows: number, cols: number, rank: number,
): Generator<void, Term[], void> {
  if (![rows, cols, rank].every(Number.isInteger) || rows < 1 || cols < 1 ||
      rows * cols !== matrix.length || rank < 0 || rank > Math.min(rows, cols)) {
    throw new RangeError('Invalid matrix dimensions or rank');
  }
  if (!rank) return [];
  const columns = Array.from({ length: cols }, (_, col) =>
    Float64Array.from({ length: rows }, (_, row) => matrix[row * cols + col]!));
  const right = Array.from({ length: cols }, (_, col) => {
    const vector = new Float64Array(cols);
    vector[col] = 1;
    return vector;
  });
  const energy = matrix.reduce((sum, x) => sum + x * x, 0);
  if (!energy) return [];
  const floor = energy * Number.EPSILON ** 2;
  for (let sweep = 0; sweep < 64; sweep++) {
    let rotated = false;
    for (let p = 0; p < cols; p++) {
      for (let q = p + 1; q < cols; q++) {
        const a = columns[p]!;
        const b = columns[q]!;
        let aa = 0, bb = 0, ab = 0;
        for (let i = 0; i < rows; i++) {
          aa += a[i]! * a[i]!;
          bb += b[i]! * b[i]!;
          ab += a[i]! * b[i]!;
        }
        if (Math.min(aa, bb) > floor && Math.abs(ab) > 1e-12 * Math.sqrt(aa * bb)) {
          const tau = (bb - aa) / (2 * ab);
          const t = (tau < 0 ? -1 : 1) / (Math.abs(tau) + Math.hypot(1, tau));
          const c = 1 / Math.hypot(1, t);
          const s = c * t;
          rotate(a, b, c, s);
          rotate(right[p]!, right[q]!, c, s);
          rotated = true;
        }
        yield;
      }
    }
    if (!rotated) break;
  }

  return columns.map((column, i) => ({
    column, horizontal: right[i]!, strength: Math.hypot(...column),
  })).filter(({ strength }) => strength > Math.sqrt(floor) * Math.max(rows, cols))
    .sort((a, b) => b.strength - a.strength)
    .slice(0, rank)
    .map(({ column, horizontal, strength }) => ({
      strength, horizontal, vertical: column.map(x => x / strength),
    }));
}

function rotate(a: Float64Array, b: Float64Array, c: number, s: number): void {
  for (let i = 0; i < a.length; i++) {
    const x = a[i]!, y = b[i]!;
    a[i] = c * x - s * y;
    b[i] = s * x + c * y;
  }
}

export function product(term: Term | undefined, row: number, col: number): number {
  return term ? term.strength * term.vertical[row]! * term.horizontal[col]! : 0;
}

// Each motif row and column appears equally often in the full cloth. Repeating
// a singular vector multiplies its norm by sqrt(clothSize / motifSize).
// Thus expanding a motif product gives exactly the corresponding full product.
export function motifRow(pattern: Pattern, y: number): number {
  return pattern === 'hem' ? Math.floor(y * motifSize / clothSize) : y % motifSize;
}

export function makeMotif(pattern: Pattern): Float64Array[] {
  const channels = Array.from({ length: 3 }, () => new Float64Array(motifSize ** 2));
  const apron = [[48, 45, 60], [155, 58, 55], [211, 167, 92], [72, 108, 103], [211, 199, 168]];
  for (let y = 0; y < motifSize; y++) {
    for (let x = 0; x < motifSize; x++) {
      let dye: readonly number[];
      if (pattern === 'hem') {
        dye = y < 24 ? [36, 32, 38] : y === 25 || y === 30 ? [120, 39, 42] : [179, 53, 47];
      } else if (pattern === 'apron') {
        const band = Math.floor(y / 2);
        dye = apron[(band + Math.floor(band / 3)) % apron.length]!;
      } else {
        const diagonal = (x + y) % 16;
        const reverse = (x - y + 32) % 16;
        const edge = Math.min(diagonal, reverse);
        dye = edge < 2 ? [143, 55, 43] : edge < 4 ? [217, 172, 106]
          : Math.abs(x % 16 - 8) + Math.abs(y % 16 - 8) < 6 ? [66, 89, 84] : [232, 213, 176];
      }
      const yarn = ((x + y) % 2 ? 4 : -4) + 3 * Math.cos(x * Math.PI / 4);
      for (let c = 0; c < channels.length; c++) {
        channels[c]![y * motifSize + x] = Math.round(dye[c]! + yarn);
      }
    }
  }
  return channels;
}

export function numberCounts(rank: number): { kept: number; full: number } {
  return { kept: 3 * rank * (2 * clothSize + 1), full: 3 * clothSize ** 2 };
}
