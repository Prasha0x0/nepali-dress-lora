// The numbers here are invented. They only test that bad results never reach the site.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { takeFinal } from '../scripts/take-final.mjs';

const dresses = ['haku_patasi', 'gunyu_cholo', 'bakkhu'], groups = ['all', ...dresses];
const prompts = () => ({ test: dresses.flatMap((dress) => Array.from({ length: 24 }, (_, i) => ({ id: `${dress}_${i}`, dress }))) });

/** Results with one mean for each setup and the half width of each interval. */
function results(app, sd15, klein, half = 0.2) {
  const score = { app_fast: app, sd15_v3: sd15, klein_detail: klein };
  const pair = (a, b) => Object.fromEntries(groups.map((g) => {
    const diff = +(score[a] - score[b]).toFixed(3);
    return [g, { diff, ci95: [+(diff - half).toFixed(3), +(diff + half).toFixed(3)], n: g === 'all' ? 72 : 24 }];
  }));
  return {
    means: Object.fromEntries(groups.map((g) => [g, Object.fromEntries(Object.entries(score).map(([k, v]) => [k, { authentic: v }]))])),
    paired: {
      'sd15_v3 - app_fast': pair('sd15_v3', 'app_fast'),
      'klein_detail - app_fast': pair('klein_detail', 'app_fast'),
      'klein_detail - sd15_v3': pair('klein_detail', 'sd15_v3'),
    },
  };
}

test('klein is clearly better than both', () => {
  const final = takeFinal(results(3, 3.3, 4), prompts(), 'klein_detail');
  assert.equal(final.chosen, 'klein_text');
  assert.equal(final.prompts, 72);
  assert.deepEqual(final.tie, [0.7, 0.5, 0.9]);
});
test('klein is not clearly better than v3, so the faster one wins', () => {
  assert.equal(takeFinal(results(3, 3.9, 4), prompts(), 'sd15_v3').chosen, 'sd15');
  assert.throws(() => takeFinal(results(3, 3.9, 4), prompts(), 'klein_detail'), /the rules choose sd15_v3/);
});
test('only one passes', () => {
  assert.equal(takeFinal(results(3, 3.1, 4), prompts(), 'klein_detail').tie, null);
  assert.equal(takeFinal(results(3, 4, 3.1), prompts(), 'sd15_v3').tie, null);
});
test('nobody passes', () => assert.equal(takeFinal(results(3, 3.1, 2.8), prompts(), 'app_fast').chosen, 'app'));
test('a loss for Haku Patasi blocks a setup', () => {
  const r = results(3, 3.1, 4);
  r.means.haku_patasi.klein_detail.authentic = 2.7;
  Object.assign(r.paired['klein_detail - app_fast'].haku_patasi, { diff: -0.3, ci95: [-0.45, -0.1] });
  assert.throws(() => takeFinal(r, prompts(), 'klein_detail'), /the rules choose app_fast/);
});
test('a comparison in the other direction is turned around', () => {
  const r = results(3, 3.3, 4), way = r.paired['klein_detail - sd15_v3'];
  r.paired['sd15_v3 - klein_detail'] = Object.fromEntries(groups.map((g) => [g, { diff: -way[g].diff, ci95: [-way[g].ci95[1], -way[g].ci95[0]], n: way[g].n }]));
  delete r.paired['klein_detail - sd15_v3'];
  assert.deepEqual(takeFinal(r, prompts(), 'klein_detail').tie, [0.7, 0.5, 0.9]);
});

const bad = [
  ['no baseline', (r) => { for (const g of groups) delete r.means[g].app_fast; }, /no means of app_fast/],
  ['a setup is missing', (r) => { for (const g of groups) delete r.means[g].sd15_v3; }, /no means of sd15_v3/],
  ['a setup that round 1 leaves out', (r) => { r.means.all.klein_lora = { authentic: 4 }; }, /round 1 leaves it out/],
  ['an unknown setup', (r) => { r.means.bakkhu.other = { authentic: 4 }; }, /unknown setup in the results: other/],
  ['a dress is missing', (r) => { delete r.means.bakkhu; }, /no means for bakkhu/],
  ['a mean is null', (r) => { r.means.all.klein_detail.authentic = null; }, /mean of klein_detail for all: null is not a number/],
  ['a mean is text', (r) => { r.means.all.klein_detail.authentic = '4.0'; }, /is not a number/],
  ['a mean is out of the scale', (r) => { r.means.all.klein_detail.authentic = 40; }, /not between 1 and 5/],
  ['a difference is null', (r) => { r.paired['klein_detail - app_fast'].haku_patasi.diff = null; }, /difference: null is not a number/],
  ['an end of the interval is null', (r) => { r.paired['klein_detail - app_fast'].all.ci95[1] = null; }, /high end: null is not a number/],
  ['no interval', (r) => { delete r.paired['klein_detail - app_fast'].all.ci95; }, /the interval needs two numbers/],
  ['the interval is turned around', (r) => { r.paired['klein_detail - app_fast'].all.ci95.reverse(); }, /low end .* is above the high end/],
  ['the difference is outside its interval', (r) => { r.paired['klein_detail - app_fast'].all.ci95 = [1.1, 1.3]; }, /outside its interval/],
  ['the difference does not fit the means', (r) => { r.paired['klein_detail - app_fast'].all.diff = 0.9; }, /does not fit the means/],
  ['a wrong number of prompts', (r) => { r.paired['klein_detail - app_fast'].all.n = 3; }, /3 prompts, but the test has 72/],
  ['a comparison is missing', (r) => { delete r.paired['sd15_v3 - app_fast']; }, /no comparison of sd15_v3 and app_fast/],
  ['klein against v3 is missing', (r) => { delete r.paired['klein_detail - sd15_v3']; }, /no comparison of klein_detail and sd15_v3/],
  ['two comparisons that do not agree', (r) => {
    r.paired['app_fast - klein_detail'] = Object.fromEntries(groups.map((g) => [g, { diff: -1, ci95: [-1.6, -0.4], n: g === 'all' ? 72 : 24 }]));
  }, /do not agree/],
  ['no comparisons at all', (r) => { delete r.paired; }, /no "means" or no "paired"/],
];
for (const [name, change, message] of bad) {
  test(`stops: ${name}`, () => {
    const r = results(3, 3.3, 4);
    change(r);
    assert.throws(() => takeFinal(r, prompts(), 'klein_detail'), message);
  });
}
test('other comparisons do not set the size of the test', () => {
  const r = results(3, 3.3, 4);
  r.paired = { 'a - b': { all: { n: 3 } }, ...r.paired };
  assert.equal(takeFinal(r, prompts(), 'klein_detail').prompts, 72);
});
test('stops: bad prompt files', () => {
  assert.throws(() => takeFinal(results(3, 3.3, 4), {}, 'klein_detail'), /no part "test"/);
  const twice = prompts();
  twice.test[1].id = twice.test[0].id;
  assert.throws(() => takeFinal(results(3, 3.3, 4), twice, 'klein_detail'), /two times/);
  const one = prompts();
  one.test = one.test.filter((p) => p.dress !== 'bakkhu');
  assert.throws(() => takeFinal(results(3, 3.3, 4), one, 'klein_detail'), /no test prompt for bakkhu/);
});
test('stops: unknown choice', () => assert.throws(() => takeFinal(results(3, 3.3, 4), prompts(), 'klein_lora'), /unknown setup: klein_lora/));
