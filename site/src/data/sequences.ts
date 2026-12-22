// Saved steps of untrained FLUX.2 klein 4B (4 steps) and klein base 4B (28 steps). sequences.json and the frames come from scripts/take-sequences.mjs,
// the words from sequence-text.json. A new delivery needs only these two files.
import type { ImageMetadata } from 'astro';
import records from './sequences.json';
import words from './sequence-text.json';
import type { DressId } from './dresses';
import { put, strings } from './text';

interface SequenceText {
  /** Two to four words for the button. */
  label: string;
  /** What the finished picture shows, for people who cannot see it. */
  alt: string;
  /** One or two sentences below the finished picture. */
  seen: string;
}

export interface SequenceFrame {
  step: number;
  image: ImageMetadata;
  sentence: string;
  alt: string;
}

const images = import.meta.glob<ImageMetadata>('../assets/sequences/*/*.webp', { eager: true, import: 'default' });
const texts = words as Record<string, SequenceText>;
const said = strings.noise;
const early = said.klein_steps as Record<string, string>;
const slow = said.klein_long_steps as Record<string, string>;

export const sequences = records.map((record) => {
  const text = texts[record.id];
  if (!text) throw new Error(`No text for sequence ${record.id}`);
  const frames: SequenceFrame[] = record.steps.map((step) => {
    const image = images[`../assets/sequences/${record.id}/${step}.webp`];
    if (!image) throw new Error(`No frame ${step} for sequence ${record.id}`);
    const last = step === record.total;
    const between = step === 0 ? early['0'] : (record.total === 4 ? early : record.total === 28 ? slow : {})[String(step)];
    return {
      step, image,
      sentence: last ? text.seen : between ?? put(said.klein_between, { step, total: record.total }),
      alt: last ? text.alt : '',
    };
  });
  // "black-forest-labs/FLUX.2-klein-base-4B@..." -> "FLUX.2 klein base 4B"
  const model = /FLUX[\w.-]*/.exec(record.model)?.[0].replaceAll('-', ' ') ?? record.model;
  return { ...record, model, long: record.total > 8, dress: record.dress as DressId, ...text, frames };
});
export type Sequence = (typeof sequences)[number];
