// The lab shows the published ratings. build() compares its means with results/v3/test1/results.json.
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import test from 'node:test';
import { build, write } from '../scripts/build-lab.mjs';

const at = (path) => new URL(path, import.meta.url);
const data = build();

for (const name of ['prompts', 'judge', 'words']) {
  test(`${name}.json is the current output of build-lab`, () => {
    assert.equal(readFileSync(at(`../src/data/lab/${name}.json`), 'utf8').replaceAll('\r\n', '\n'), write(data[name]));
  });
}

test('there are 24 prompts for each dress, eight in each language', () => {
  assert.equal(data.prompts.length, 72);
  for (const dress of ['haku-patasi', 'gunyu-cholo', 'bakkhu']) {
    for (const lang of ['en', 'ne', 'mix']) assert.equal(data.prompts.filter((p) => p.dress === dress && p.lang === lang).length, 8);
  }
});

test('each picture to judge exists', () => {
  assert.equal(data.judge.length, 27);
  for (const j of data.judge) assert.ok(existsSync(at(`../src/assets/final/${j.id.replace('klein_text', 'klein')}.webp`)), j.id);
});
