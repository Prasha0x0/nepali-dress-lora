// When does the 3D view lower its resolution, and when does it not?
import assert from 'node:assert/strict';
import test from 'node:test';
import { healthy, judge, learn, newPace } from '../src/scene/pace.ts';

const now = (dpr = 1.25, extra = {}) => ({ dpr, canTier: false, shadows: true, ...extra });
const gaps = (ms) => Array.from({ length: 20 }, () => ms);
const TARGET = 1000 / 60;

test('a display with 30 pictures in a second is not a slow device', () => {
  const pace = newPace();
  learn(pace, gaps(33.3));
  for (let i = 0; i < 20; i++) assert.equal(judge(pace, 33.4, TARGET, now(1.25, { canTier: true })).do, 'keep');
});
test('some long gaps while the page loads do not change the measurement', () => {
  const pace = newPace();
  learn(pace, [...gaps(16.7), 250, 90, 120]);
  assert.ok(Math.abs(pace.interval - 16.7) < 0.1);
  learn(pace, [400, 400]);
  assert.ok(Math.abs(pace.interval - 16.7) < 0.1, 'two gaps are not enough');
});
test('a slow device gets a smaller picture after two slow series', () => {
  const pace = newPace();
  assert.equal(judge(pace, 34, TARGET, now()).do, 'keep');
  const step = judge(pace, 34, TARGET, now());
  assert.equal(step.do, 'cut');
  assert.ok(Math.abs(step.dpr - 1) < 1e-9);
  assert.equal(judge(pace, 22, TARGET, now(1)).do, 'keep', 'the cut has helped');
});
test('a cut without a gain goes back, and no other cut follows', () => {
  const pace = newPace();
  judge(pace, 33.3, TARGET, now());
  assert.equal(judge(pace, 33.3, TARGET, now()).do, 'cut');
  assert.deepEqual(judge(pace, 33.2, TARGET, now(1)), { do: 'undo', dpr: 1.25 });
  const plain = now(1.25, { shadows: false });
  for (let i = 0; i < 10; i++) assert.equal(judge(pace, 33.3, TARGET, plain).do, 'keep');
  // The shadows can still go when the picture stays too slow.
  judge(pace, 33.3, TARGET, now());
  assert.equal(judge(pace, 33.3, TARGET, now()).do, 'shadows');
});
test('the healthy time follows the display and the limiter', () => {
  const near = (hz, fps, ms) => assert.ok(Math.abs(healthy(1000 / hz, 1000 / fps) - ms) < 0.1, `${hz} Hz, ${fps} fps`);
  near(30, 60, 33.3); near(60, 60, 16.7); near(120, 60, 16.7);
  near(30, 40, 33.3); near(60, 40, 33.3); near(120, 40, 25);
});
test('three refreshes for one picture on a 120 Hz display are too slow', () => {
  const pace = newPace(1000 / 120);
  judge(pace, 25, TARGET, now());
  assert.equal(judge(pace, 25, TARGET, now()).do, 'cut');
});
test('frames that are faster than the known display show another display', () => {
  const pace = newPace(33.3);
  assert.equal(judge(pace, 16.7, TARGET, now()).do, 'keep');
  assert.ok(Math.abs(pace.interval - 16.7) < 0.1);
});
test('another display starts a new decision', () => {
  const pace = newPace();
  pace.settled = true;
  learn(pace, gaps(17));
  assert.equal(pace.settled, true, 'the same display');
  learn(pace, gaps(8.3));
  assert.equal(pace.settled, false);
});
test('one slow series alone changes nothing', () => {
  const pace = newPace();
  for (let i = 0; i < 10; i++) { assert.equal(judge(pace, 40, TARGET, now()).do, 'keep'); assert.equal(judge(pace, 17, TARGET, now()).do, 'keep'); }
});
test('a very slow device goes to the next tier, then the shadows go', () => {
  const pace = newPace();
  judge(pace, 70, TARGET, now(1.25, { canTier: true }));
  assert.equal(judge(pace, 70, TARGET, now(1.25, { canTier: true })).do, 'tier');
  judge(pace, 30, TARGET, now(0.7));
  assert.equal(judge(pace, 30, TARGET, now(0.7)).do, 'shadows');
  judge(pace, 30, TARGET, now(0.7, { shadows: false }));
  assert.equal(judge(pace, 30, TARGET, now(0.7, { shadows: false })).do, 'keep');
});
