// The frozen test. `final.json` is null until the results exist: the pages then hide every part that needs them.
// scripts/take-final.mjs fills the file from the results of the project. The words are in final-text.json.
import raw from './final.json';
import text from './final-text.json';
import now from './final-now.json';
import { put } from './text';

export const setupIds = ['app', 'sd15', 'klein_text', 'klein_lora'] as const;
export const groupIds = ['all', 'haku_patasi', 'gunyu_cholo', 'bakkhu'] as const;
export type SetupId = (typeof setupIds)[number];
export type GroupId = (typeof groupIds)[number];
export type Group = Record<GroupId, number>;
/** Mean difference, low end and high end of its 95% interval. */
export type Paired = Record<GroupId, [number, number, number]>;
export interface FinalResults {
  prompts: number;
  chosen: SetupId;
  /** Mean scores. A setup that was not in the test is absent. */
  scores: Partial<Record<SetupId, Group>>;
  /** Key: the setup that is compared with the present app. */
  fromApp: Partial<Record<SetupId, Paired>>;
  /** Set when the SD 1.5 setup and a klein setup both passed: the difference of klein minus SD 1.5. */
  tie: { klein: SetupId; difference: [number, number, number] } | null;
}

/** `now` holds the words for the time before the results. */
export { now, text };
/** The photo list of the new round, and the prompts that were used for choices. */
export const round = { photos: 115, haku: 48, gunyu: 38, bakkhu: 29, dev: 24 };
export const final = raw as FinalResults | null;

export const two = (n: number) => n.toFixed(2).replace(/^-0\.00$/, '0.00');
export const signed = (n: number) => `${Number(two(n)) > 0 ? '+' : ''}${two(n)}`;

export const rows = final ? setupIds.filter((id) => final.scores[id]).map((id) => ({
  id, ...text.setups[id], score: final.scores[id]!, paired: final.fromApp[id] ?? null,
})) : [];

/** The sentence for one comparison: above zero, below zero, or an interval that includes zero. */
export function verdict(id: SetupId, group: GroupId = 'all'): string {
  const [diff, low, high] = final!.fromApp[id]![group];
  const words = low > 0 ? text.better : high < 0 ? text.worse : text.unclear;
  return put(words, { setup: text.setups[id].name, other: text.setups.app.name, diff: signed(diff), low: signed(low), high: signed(high), pct: 95 });
}

const chosen = final?.chosen;
const values = final && chosen ? { setup: text.setups[chosen].name, score: two(final.scores[chosen]!.all), app: two(final.scores.app!.all) } : null;
export const decision = chosen ? text.decision[chosen] : '';
export const tie = final?.tie ? (() => {
  const { klein, difference: [diff, low, high] } = final.tie!;
  const won = final.chosen === klein;
  return put(won ? text.tie.klein : text.tie.sd15, {
    winner: text.setups[won ? klein : 'sd15'].name, other: text.setups[won ? 'sd15' : klein].name,
    diff: signed(diff), low: signed(low), high: signed(high),
  });
})() : '';
export const abstract = values ? put(chosen === 'app' ? text.abstract_app : text.abstract, values) : '';
export const finding = values ? put(chosen === 'app' ? text.finding_app : text.finding, values) : '';
export const review = [...text.review.slice(0, 3), final ? text.review[3]! : now.review_now].map((line) => put(line, round));
