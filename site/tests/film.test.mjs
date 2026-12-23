// The script of the opening film: no jumps, no gaps, no words on top of other words.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { chapters, cues, DURATION, ENTRIES, filmAt, needsAt, newFilmFrame, WIPES } from '../src/scene/film-timeline.ts';

const STEP = 1 / 60;
/** The largest change that one frame may make. */
const LIMITS = {
  dim: 0.02, light: 0.02, blur: 0.05, size: 0.06, fx: 0.05, fy: 0.03, ax: 0.01, ay: 0.01, pitch: 0.01, bx: 0.01, bz: 0.03,
  props: 0.05, lift: 0.01, strands: 0.05, gather: 0.05, fray: 0.05, gap: 0.02, mix: 0.05,
};
const copy = (value) => structuredClone(value);
const shows = (f) => f.show > 0.001;

function near(before, after, what) {
  for (const [key, most] of Object.entries(LIMITS)) {
    // At the end of the mist, the next place becomes the only place.
    if (key === 'mix' && before.to !== after.to) continue;
    assert.ok(Math.abs(after[key] - before[key]) <= most, `${what}: ${key} jumps from ${before[key]} to ${after[key]}`);
  }
  before.figures.forEach((a, i) => {
    const b = after.figures[i];
    assert.ok(Math.abs(a.show - b.show) <= 0.05, `${what}: dress ${i} appears at once`);
    if (!shows(a) || !shows(b)) return;
    for (const [key, most] of [['form', 0.03], ['x', 0.04]]) assert.ok(Math.abs(a[key] - b[key]) <= most, `${what}: ${key} of dress ${i} jumps`);
    // Loose points do not turn with the dress.
    if (Math.max(a.form, b.form) > 0.5) assert.ok(Math.abs(a.yaw - b.yaw) <= 0.03, `${what}: dress ${i} jumps in its turn`);
  });
  if (before.cloth && after.cloth) before.steps.forEach((s, i) => assert.ok(Math.abs(s - after.steps[i]) <= 0.08, `${what}: cloth ${i} skips a step`));
}

for (const tall of [false, true]) {
  test(`camera, light and dresses move without a jump (${tall ? 'tall' : 'wide'})`, () => {
    let last = copy(filmAt(0, tall));
    for (let i = 1; i <= DURATION * 60; i++) {
      const now = copy(filmAt(Math.min(i * STEP, DURATION - 1e-6), tall)), at = `${now.time.toFixed(2)} s`;
      if (now.a.scene === last.a.scene) near(last.a, now.a, at);
      else {
        assert.ok(last.weave > 0.98, `${at}: the scene changes without the woven band`);
        near(last.b, now.a, at);
      }
      last = now;
    }
  });

  test(`the last frame is the first frame (${tall ? 'tall' : 'wide'})`, () => {
    const end = copy(filmAt(DURATION - 1e-6, tall)), start = copy(filmAt(0, tall));
    assert.equal(end.weave, 0);
    assert.equal(end.a.from, start.a.from);
    // gap and fray belong to the cloths, and no cloth hangs here.
    for (const key of Object.keys(LIMITS)) if (key !== 'gap' && key !== 'fray') assert.ok(Math.abs(end.a[key] - start.a[key]) < 1e-3, `${key}: ${end.a[key]} and ${start.a[key]}`);
    assert.equal(end.a.cloth, 0);
    end.a.figures.forEach((f, i) => {
      const s = start.a.figures[i];
      assert.ok(Math.abs(f.show - s.show) < 1e-3 && Math.abs(f.form - s.form) < 1e-3, `dress ${i}`);
      if (shows(f)) assert.ok(Math.abs(f.x - s.x) < 1e-3, `place of dress ${i}`);
    });
    assert.equal(end.cue, start.cue);
    assert.ok(Math.abs(end.opacity - start.opacity) < 1e-3);
  });
}

test('chapters are in order and inside the film', () => {
  assert.equal(chapters[0].at, 0);
  chapters.forEach((c, i) => {
    assert.ok(c.at < DURATION);
    if (i) assert.ok(c.at > chapters[i - 1].at, c.id);
    assert.equal(filmAt(c.at + 0.01, false).chapter, i);
  });
});

test('two lines never show at the same time, and each one can be read', () => {
  cues.forEach((c, i) => {
    assert.ok(c.to - c.from >= 1.4, `${c.id} is too short`);
    if (i) assert.ok(c.from >= cues[i - 1].to, `${c.id} starts before ${cues[i - 1].id} ends`);
  });
  assert.ok(cues.at(-1).to <= DURATION + cues[0].from);
  for (const [from, to] of WIPES) for (let t = from; t < to - 0.4; t += 0.05) assert.ok(filmAt(t, false).opacity < 0.05, `words on the woven band at ${t}`);
});

test('the score has only measured values, and each one can be read', () => {
  const score = cues.find((c) => c.id === 'score');
  let first = 0, last = 0;
  for (let t = score.from + 0.4; t < score.to - 0.4; t += 0.01) {
    const { count } = filmAt(t, false);
    if (count === 0) first += 0.01;
    if (count === 1) last += 0.01;
  }
  assert.ok(first > 1 && last > 1, `${first} s and ${last} s`);
});

test('a line that names a part has a point on the dress of its scene', () => {
  for (const c of cues.filter((c) => /_(edge|sash|part)$/.test(c.id))) {
    let last;
    for (let t = c.from + 0.02; t < c.to; t += STEP) {
      const f = filmAt(t, false), m = f.mark;
      assert.equal(m.dress, f.a.scene, c.id);
      if (last !== undefined) assert.ok(Math.abs(m.y - last) < 0.02, `${c.id} jumps`);
      last = m.y;
    }
  }
  assert.equal(filmAt(2, false).mark.dress, -1);
});

test('every line, chapter and saved step exists', async () => {
  const read = async (file) => JSON.parse(await readFile(new URL(`../src/data/${file}.json`, import.meta.url), 'utf8'));
  const [text, film, sequences] = await Promise.all([read('film-text'), read('film-steps'), read('sequences')]);
  for (const c of chapters) assert.ok(text.player.chapters[c.id], c.id);
  const page = await readFile(new URL('../src/components/Film.astro', import.meta.url), 'utf8');
  for (const c of cues) assert.match(page, new RegExp(`(data-cue="${c.id}"|id: '${c.id}')`), c.id);
  const dresses = film.runs.map((id) => {
    const run = sequences.find((s) => s.id === id);
    for (const step of film.steps) assert.ok(run.steps.includes(step), `${id} has no step ${step}`);
    assert.equal(film.steps.at(-1), run.total);
    return run.dress;
  });
  assert.deepEqual(dresses, ['haku-patasi', 'gunyu-cholo', 'bakkhu']);
});

test('the parts that a moment needs are the parts that it shows', () => {
  for (let t = 3; t < DURATION; t += 0.05) {
    const f = filmAt(t, false), need = needsAt(t);
    for (const s of f.weave > 0 ? [f.a, f.b] : [f.a]) assert.ok(need & (1 << s.scene), `${t}: scene ${s.scene}`);
  }
  for (const at of ENTRIES) assert.equal(filmAt(at, false).weave, 0);
});

test('a frame makes no new objects', () => {
  const out = newFilmFrame(), a = out.a, b = out.b, figures = a.figures;
  assert.equal(filmAt(15, true, out), out);
  assert.ok(out.a === a && out.b === b && a.figures === figures);
  assert.equal(filmAt(1, false), filmAt(40, false));
  assert.equal(filmAt(-1, false).time, DURATION - 1);
  assert.equal(filmAt(Number.NaN, false).time, 0);
});
