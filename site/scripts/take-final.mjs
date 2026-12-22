// Takes the results of round 1 of the frozen test into the site.
// use: node scripts/take-final.mjs <results.json> <eval_prompts.json> <chosen setup: app_fast | sd15_v3 | klein_detail>
// EVAL_PLAN.md holds the rules that name the chosen setup. This script applies them again and stops if anything does not agree.
import { readFile, writeFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';

/** The setups of round 1: name on the site, key in the results. Every one must be there. */
const setups = { app: 'app_fast', sd15: 'sd15_v3', klein_text: 'klein_detail' };
/** Setups of the plan that round 1 leaves out. They must not be in the results. */
const leftOut = ['klein_lora'];
const dresses = ['haku_patasi', 'gunyu_cholo', 'bakkhu'];
const groups = ['all', ...dresses];

const stop = (message) => { throw new Error(message); };

/** The number of test prompts for each group. Each setup drew one picture for each prompt. */
function sizes(prompts) {
  const test = prompts?.test;
  if (!Array.isArray(test) || !test.length) stop('the prompt file has no part "test"');
  if (new Set(test.map((p) => p.id)).size !== test.length) stop('the prompt file has an id two times');
  const strange = test.find((p) => !dresses.includes(p.dress));
  if (strange) stop(`prompt ${strange.id}: unknown dress ${strange.dress}`);
  const size = Object.fromEntries(groups.map((g) => [g, g === 'all' ? test.length : test.filter((p) => p.dress === g).length]));
  for (const g of groups) if (!size[g]) stop(`no test prompt for ${g}`);
  return size;
}

const number = (value, where) => (typeof value === 'number' && Number.isFinite(value) ? value : stop(`${where}: ${JSON.stringify(value)} is not a number`));

export function takeFinal(results, prompts, chosenKey) {
  const size = sizes(prompts);
  const { means, paired } = results ?? {};
  if (!means || !paired) stop('the results have no "means" or no "paired"');

  const known = Object.values(setups);
  const scores = {};
  for (const g of groups) {
    if (!means[g]) stop(`no means for ${g}`);
    for (const key of Object.keys(means[g])) {
      if (leftOut.includes(key)) stop(`${key} is in the results, but round 1 leaves it out`);
      if (!known.includes(key)) stop(`unknown setup in the results: ${key}`);
    }
    for (const [id, key] of Object.entries(setups)) {
      if (!means[g][key]) stop(`no means of ${key} for ${g}`);
      const score = number(means[g][key].authentic, `mean of ${key} for ${g}`);
      if (score < 1 || score > 5) stop(`mean of ${key} for ${g}: ${score} is not between 1 and 5`);
      (scores[id] ??= {})[g] = score;
    }
  }

  /** The record "first - second" of the results, checked: for each group [difference, low end, high end]. */
  function read(first, second) {
    const name = `${setups[first]} - ${setups[second]}`, record = paired[name];
    if (!record) return null;
    return Object.fromEntries(groups.map((g) => {
      const where = `${name}, ${g}`, { diff, ci95, n } = record[g] ?? stop(`${where}: missing`);
      if (!Array.isArray(ci95) || ci95.length !== 2) stop(`${where}: the interval needs two numbers`);
      const d = number(diff, `${where}, difference`), low = number(ci95[0], `${where}, low end`), high = number(ci95[1], `${where}, high end`);
      if (low > high) stop(`${where}: the low end ${low} is above the high end ${high}`);
      if (d < low || d > high) stop(`${where}: the difference ${d} is outside its interval`);
      if (number(n, `${where}, n`) !== size[g]) stop(`${where}: ${n} prompts, but the test has ${size[g]}`);
      // Each number is rounded to 3 places.
      const fromMeans = scores[first][g] - scores[second][g];
      if (Math.abs(d - fromMeans) > 0.002) stop(`${where}: the difference ${d} does not fit the means (${fromMeans.toFixed(3)})`);
      return [g, [d, low, high]];
    }));
  }

  function compare(a, b) {
    const way = read(a, b), other = read(b, a);
    const back = other && Object.fromEntries(groups.map((g) => [g, [-other[g][0], -other[g][2], -other[g][1]]]));
    if (!way && !back) stop(`no comparison of ${setups[a]} and ${setups[b]}`);
    if (way && back && groups.some((g) => way[g].some((v, i) => Math.abs(v - back[g][i]) > 0.02))) stop(`the two comparisons of ${setups[a]} and ${setups[b]} do not agree`);
    return way ?? back;
  }

  const fromApp = { sd15: compare('sd15', 'app'), klein_text: compare('klein_text', 'app') };
  // Rules 1 and 2: who can replace the app.
  const passes = (id) => fromApp[id].all[1] > 0 && fromApp[id].haku_patasi[1] > -0.5 && fromApp[id].haku_patasi[0] >= -0.25;
  // Rule 4: if nobody passes, the app stays.
  let byRule = passes('klein_text') ? 'klein_text' : passes('sd15') ? 'sd15' : 'app', tie = null;
  // Rule 5: if both pass, klein must be clearly better than the faster setup.
  if (passes('klein_text') && passes('sd15')) {
    tie = compare('klein_text', 'sd15').all;
    byRule = tie[1] > 0 ? 'klein_text' : 'sd15';
  }
  const chosen = Object.keys(setups).find((id) => setups[id] === chosenKey) ?? stop(`unknown setup: ${chosenKey}`);
  if (chosen !== byRule) stop(`the rules choose ${setups[byRule]}, not ${chosenKey}`);
  return { prompts: size.all, chosen, scores, fromApp, tie };
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? '').href) {
  const [resultsFile, promptsFile, chosenKey] = process.argv.slice(2);
  if (!chosenKey) {
    console.error('use: node scripts/take-final.mjs <results.json> <eval_prompts.json> <chosen setup>');
    process.exit(2);
  }
  const json = async (file) => JSON.parse(await readFile(file, 'utf8'));
  try {
    const final = takeFinal(await json(resultsFile), await json(promptsFile), chosenKey);
    await writeFile('src/data/final.json', `${JSON.stringify(final, null, 2)}\n`);
    console.log(`src/data/final.json: ${final.prompts} prompts, chosen ${chosenKey}`);
  } catch (error) {
    console.error(`Nothing written. ${error.message}`);
    process.exit(1);
  }
}
