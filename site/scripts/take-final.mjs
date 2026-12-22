// Takes the results of the frozen test into the site.
// use: node scripts/take-final.mjs <results.json> <chosen setup: app_fast | sd15_v3 | klein_detail | klein_lora>
// The rule in EVAL_PLAN.md names the chosen setup. This script checks the choice against that rule.
import { readFile, writeFile } from 'node:fs/promises';

const [file, chosenKey] = process.argv.slice(2);
const { means, paired } = JSON.parse(await readFile(file, 'utf8'));
const keys = { app: 'app_fast', sd15: 'sd15_v3', klein_text: 'klein_detail', klein_lora: 'klein_lora' };
const groups = ['all', 'haku_patasi', 'gunyu_cholo', 'bakkhu'];
const compare = (a, b) => {
  const way = paired[`${a} - ${b}`], back = paired[`${b} - ${a}`];
  if (!way && !back) throw new Error(`no comparison of ${a} and ${b}`);
  return Object.fromEntries(groups.map((g) => {
    const { diff, ci95: [low, high] } = (way ?? back)[g];
    return [g, way ? [diff, low, high] : [-diff, -high, -low]];
  }));
};
const scores = {}, fromApp = {};
for (const [id, key] of Object.entries(keys)) {
  if (!means.all[key]) { console.log(`not in the results: ${key}`); continue; }
  scores[id] = Object.fromEntries(groups.map((g) => [g, means[g][key].authentic]));
  if (id !== 'app') fromApp[id] = compare(key, keys.app);
}
// Rules 1 to 5 of the plan.
const passes = (id) => fromApp[id] && fromApp[id].all[1] > 0 && fromApp[id].haku_patasi[1] > -0.5 && fromApp[id].haku_patasi[0] >= -0.25;
const chosen = Object.keys(keys).find((id) => keys[id] === chosenKey);
if (!chosen || !scores[chosen]) throw new Error(`unknown setup: ${chosenKey}`);
const above = (a, b) => compare(keys[a], keys[b]).all[1] > 0;
const klein = passes('klein_text') && passes('klein_lora')
  ? (above('klein_lora', 'klein_text') ? 'klein_lora' : 'klein_text')
  : ['klein_text', 'klein_lora'].find(passes);
let byRule = klein ?? (passes('sd15') ? 'sd15' : 'app');
let tie = null;
if (klein && passes('sd15')) {
  byRule = above(klein, 'sd15') ? klein : 'sd15';
  tie = { klein, difference: compare(keys[klein], keys.sd15).all };
}
if (chosen !== byRule) throw new Error(`the rule chooses ${keys[byRule]}, not ${chosenKey}`);
const pair = Object.values(paired).find((p) => p.all.n);
await writeFile('src/data/final.json', `${JSON.stringify({ prompts: pair.all.n, chosen, scores, fromApp, tie }, null, 2)}\n`);
console.log(`src/data/final.json: ${pair.all.n} prompts, chosen ${chosen}`);
