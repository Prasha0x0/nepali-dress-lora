import test from 'node:test';
import assert from 'node:assert/strict';
import {
  clothSize, makeMotif, maxRank, motifRow, motifSize, numberCounts,
  patternNames, product, truncatedSvd,
} from '../src/scripts/lab/svd.ts';
import { buildWordIndex, matchWords } from '../src/scripts/lab/word-match.ts';

function solve(matrix, rows, cols, rank) {
  const job = truncatedSvd(Float64Array.from(matrix), rows, cols, rank);
  let step = job.next();
  while (!step.done) step = job.next();
  return step.value;
}

function close(actual, expected, tolerance = 1e-8) {
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} differs from ${expected}`);
}

test('truncation keeps the dominant singular direction of a non-diagonal matrix', () => {
  const [first, second] = solve([3, 1, 1, 3], 2, 2, 2);
  close(first.strength, 4);
  close(second.strength, 2);
  const [only] = solve([3, 1, 1, 3], 2, 2, 1);
  for (let y = 0; y < 2; y++) {
    for (let x = 0; x < 2; x++) close(product(only, y, x), 2);
  }
});

test('zero, rank-deficient and rectangular matrices', () => {
  assert.deepEqual(solve([0, 0, 0, 0], 2, 2, 2), []);
  const terms = solve([1, -2, 2, -4, 3, -6], 3, 2, 2);
  assert.equal(terms.length, 1);
  close(product(terms[0], 2, 1), -6);
  close(terms[0].strength, Math.sqrt(70));
  assert.throws(() => solve([1, 2], 2, 2, 1), RangeError);
});

test('the expanded SVD rebuilds every colour of each cloth', () => {
  for (const pattern of Object.keys(patternNames)) {
    const visits = new Uint16Array(motifSize);
    for (let y = 0; y < clothSize; y++) visits[motifRow(pattern, y)]++;
    assert.ok(visits.every(n => n === clothSize / motifSize));
    assert.equal(clothSize % motifSize, 0);
    for (const channel of makeMotif(pattern)) {
      const terms = solve(channel, motifSize, motifSize, maxRank);
      for (let y = 0; y < motifSize; y++) {
        for (let x = 0; x < motifSize; x++) {
          const total = terms.reduce((sum, term) => sum + product(term, y, x), 0);
          close(total, channel[y * motifSize + x], 1e-6);
        }
      }
      for (let i = 0; i < terms.length; i++) {
        const a = terms[i];
        for (let j = 0; j <= i; j++) {
          const b = terms[j];
          const dot = (v, w) => v.reduce((s, n, k) => s + n * w[k], 0);
          close(dot(a.horizontal, b.horizontal), i === j ? 1 : 0);
          close(dot(a.vertical, b.vertical), i === j ? 1 : 0);
        }
      }
    }
  }
  const r = maxRank;
  assert.deepEqual(numberCounts(r), { kept: 3 * r * (clothSize + 1 + clothSize), full: 3 * clothSize ** 2 });
});

const index = buildWordIndex([
  ['cloth', ['कपडा'], ['kapada']],
  ['hem', [], ['kapada ko kinaar']],
  ['edge', [], ['kinaar']],
  ['border', [], ['kinaar']],
  ['coffee', [], ['café']],
  ['art', ['कला'], []],
]);

test('longest whole entry wins, preserving whitespace, punctuation and source offsets', () => {
  const text = '🧵 KAPADA  ko\tkinaar, कपडा! kapadax kinaar';
  const found = matchWords(text, index).map(m => [text.slice(m.start, m.end), m.english]);
  assert.deepEqual(found, [
    ['KAPADA  ko\tkinaar', ['hem']], ['कपडा', ['cloth']], ['kinaar', ['edge', 'border']],
  ]);
});

test('folds Unicode forms without changing the original spelling or offsets', () => {
  const text = 'Cafe\u0301? ＫＡＰＡＤＡ कला कलाकार';
  assert.deepEqual(matchWords(text, index).map(m => text.slice(m.start, m.end)),
    ['Cafe\u0301', 'ＫＡＰＡＤＡ', 'कला']);
  const nukta = buildWordIndex([['example', ['क़'], []]]);
  assert.deepEqual(matchWords('क\u093c', nukta), [{ start: 0, end: 2, english: ['example'] }]);
});

test('falls back to a shorter entry when a longer phrase is interrupted', () => {
  assert.deepEqual(matchWords('kapada, ko kinaar', index).map(m => m.english),
    [['cloth'], ['edge', 'border']]);
  assert.deepEqual(matchWords('', index), []);
});
