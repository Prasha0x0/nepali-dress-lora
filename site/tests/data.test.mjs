// The numbers on the site are the numbers of the published result files.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const text = (path) => readFileSync(new URL(path, import.meta.url), 'utf8');
const json = (path) => JSON.parse(text(path));
const names = { app: 'app_fast', sd15: 'sd15_v3', klein_text: 'klein_detail' };

test('round 1 scores', () => {
  const site = json('../src/data/final.json'), run = json('../../results/v3/test1/results.json').means;
  for (const [setup, groups] of Object.entries(site.scores)) {
    for (const [group, score] of Object.entries(groups)) assert.ok(Math.abs(score - run[group][names[setup]].authentic) < 0.0011, `${setup} ${group}`);
  }
});

test('the README gives the same headline scores', () => {
  const { scores } = json('../src/data/final.json'), readme = text('../../README.md');
  for (const setup of ['app', 'klein_text']) assert.match(readme, new RegExp(`\\b${scores[setup].all.toFixed(2).replace('.', '\\.')}\\b`));
});

test('translator scores', () => {
  const all = JSON.stringify(json('../../results/translator/summary.json'));
  assert.match(all, /2\.24|2\.23\d|2\.24\d/);
  assert.match(all, /3\.22|3\.21\d|3\.22\d/);
});

test('each saved run has its frames and words', () => {
  const words = json('../src/data/sequence-text.json');
  for (const run of json('../src/data/sequences.json')) {
    assert.ok(words[run.id], run.id);
    for (const step of run.steps) assert.ok(readFileSync(new URL(`../src/assets/sequences/${run.id}/${step}.webp`, import.meta.url)).length > 1000);
  }
});
