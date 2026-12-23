// Makes the data of the lab from the published test files of this repository. Run it from site/ after a change to the
// results: node scripts/build-lab.mjs. It writes nothing if its means differ from results/v3/test1/results.json.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const repo = new URL('../../', import.meta.url);
const text = (path) => readFileSync(new URL(path, repo), 'utf8');
const json = (path) => JSON.parse(text(path));
const lines = (path) => text(path).trim().split(/\r?\n/).map((line) => JSON.parse(line));

export const SETUPS = { app_fast: 'app', sd15_v3: 'sd15', klein_detail: 'klein_text' };
const RATERS = [['claude', 'Claude model'], ['gpt', 'GPT model']];
const DRESSES = ['haku_patasi', 'gunyu_cholo', 'bakkhu'];
const page = (dress) => dress.replace('_', '-');
const mean = (list) => list.reduce((a, b) => a + b, 0) / list.length;
const round = (v) => Math.round(v * 1000) / 1000;

export function build() {
  const [head, ...rows] = text('results/v3/test1/KEY.csv').trim().split(/\r?\n/).map((line) => line.split(','));
  const key = rows.map((row) => Object.fromEntries(head.map((name, i) => [name, row[i]])));
  const ratings = RATERS.map(([file]) => new Map(lines(`results/v3/test1/${file}.jsonl`).map((r) => [r.id, r])));
  const asked = json('training/eval_prompts.json').test;

  /** Both ratings of one picture. */
  const pictures = new Map();
  for (const k of key) {
    const both = ratings.map((map) => map.get(k.id));
    if (both.some((r) => !r)) throw new Error(`${k.id} has no rating from both models`);
    pictures.set(`${k.prompt_id} ${SETUPS[k.system]}`, both);
  }

  const prompts = asked.map((p) => ({
    id: p.id, dress: page(p.dress), lang: p.lang, prompt: p.prompt, meaning: p.meaning_en,
    scores: Object.fromEntries(Object.values(SETUPS).map((setup) => {
      const both = pictures.get(`${p.id} ${setup}`);
      if (!both) throw new Error(`No picture of ${setup} for ${p.id}`);
      const raters = both.map((r) => ({ dress: r.authentic, quality: r.quality, follows: r.follows_prompt }));
      return [setup, {
        dress: mean(raters.map((r) => r.dress)), quality: mean(raters.map((r) => r.quality)), follows: mean(raters.map((r) => r.follows)), raters,
      }];
    })),
  }));

  // The published means must come out again.
  const published = json('results/v3/test1/results.json').means;
  for (const group of ['all', ...DRESSES]) {
    const some = prompts.filter((p) => group === 'all' || p.dress === page(group));
    for (const [name, setup] of Object.entries(SETUPS)) {
      for (const [field, own] of [['authentic', 'dress'], ['quality', 'quality'], ['follows_prompt', 'follows']]) {
        const got = mean(some.map((p) => p.scores[setup][own])), want = published[group][name][field];
        if (Math.abs(got - want) > 0.0011) throw new Error(`${group} ${name} ${field}: ${round(got)} here, ${want} published`);
      }
    }
  }

  const judge = json('results/v3/test1/typical.json').map((t) => {
    const setup = SETUPS[t.setup], p = asked.find((x) => x.id === t.prompt_id), both = pictures.get(`${t.prompt_id} ${setup}`);
    const raters = both.map((r, i) => ({ name: RATERS[i][1], dress: r.authentic, quality: r.quality, note: r.note }));
    const dressScore = mean(raters.map((r) => r.dress));
    if (Math.abs(dressScore - t.authentic) > 0.001) throw new Error(`${t.dress} ${t.setup} ${t.place}: the scores differ`);
    return {
      id: `${t.dress}-${setup}-${t.place}`, dress: page(t.dress), setup, place: t.place, prompt: p.prompt, meaning: p.meaning_en,
      dressScore, quality: mean(raters.map((r) => r.quality)), raters,
    };
  });

  const words = json('training/translator_prompt.json').words.map((w) => [w.en, w.ne ?? [], w.roman ?? []]);
  return { prompts, judge, words };
}

/** One entry on each line, so that a change is easy to read. */
export const write = (list) => `[\n${list.map((entry) => JSON.stringify(entry)).join(',\n')}\n]\n`;

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const data = build(), dir = new URL('../src/data/lab/', import.meta.url);
  mkdirSync(dir, { recursive: true });
  for (const [name, list] of Object.entries(data)) {
    writeFileSync(new URL(`${name}.json`, dir), write(list));
    console.log(`src/data/lab/${name}.json: ${list.length} entries`);
  }
}
