import type { ImageMetadata } from 'astro';
import records from './denoise-runs.json';

export type PromptLanguage = 'en' | 'ne' | 'mix';

interface SavedStep {
  step: number;
  t: number;
  signal_left: number;
}

interface RunRecord {
  id: string;
  lang: PromptLanguage;
  dress: string;
  seed: number;
  prompt: string;
  sent: string;
  negative: string;
  model: string;
  guidance: number;
  width: number;
  height: number;
  steps: SavedStep[];
}

export interface DenoiseStep extends SavedStep {
  held: ImageMetadata;
  expected: ImageMetadata;
}

export interface DenoiseRun extends Omit<RunRecord, 'steps'> {
  start: ImageMetadata;
  steps: DenoiseStep[];
}

const images = import.meta.glob<ImageMetadata>('../assets/denoise/*/*.webp', {
  eager: true,
  import: 'default',
});

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function isPositiveInteger(value: unknown): value is number {
  return isFiniteNumber(value) && Number.isInteger(value) && value > 0;
}

function isSavedStep(value: unknown): value is SavedStep {
  return isObject(value)
    && isPositiveInteger(value.step)
    && isFiniteNumber(value.t)
    && isFiniteNumber(value.signal_left)
    && value.signal_left >= 0 && value.signal_left <= 1;
}

function isRunRecord(value: unknown): value is RunRecord {
  return isObject(value)
    && typeof value.id === 'string'
    && (value.lang === 'en' || value.lang === 'ne' || value.lang === 'mix')
    && typeof value.dress === 'string'
    && isFiniteNumber(value.seed)
    && typeof value.prompt === 'string'
    && typeof value.sent === 'string'
    && typeof value.negative === 'string'
    && typeof value.model === 'string'
    && isFiniteNumber(value.guidance)
    && isPositiveInteger(value.width) && isPositiveInteger(value.height)
    && Array.isArray(value.steps) && value.steps.length > 0
    && value.steps.every(isSavedStep);
}

function resolveRun(value: unknown): DenoiseRun | undefined {
  if (!isRunRecord(value)) return;
  const directory = `../assets/denoise/${value.id}`;
  const start = images[`${directory}/x_0.webp`];
  if (!start) return;

  const steps: DenoiseStep[] = [];
  for (const step of [...value.steps].sort((a, b) => a.step - b.step)) {
    if (step.step !== steps.length + 1) return;
    const held = images[`${directory}/x_${step.step}.webp`];
    const expected = images[`${directory}/x0_${step.step}.webp`];
    if (!held || !expected) return;
    steps.push({ ...step, held, expected });
  }
  return { ...value, start, steps };
}

const source: unknown = records;
export const runs: DenoiseRun[] = [];
if (Array.isArray(source)) {
  for (const record of source) {
    const run = resolveRun(record);
    if (run) runs.push(run);
  }
}

const percent = new Intl.NumberFormat('en', {
  style: 'percent',
  maximumSignificantDigits: 3,
});

export function stepSentence(step: number, total: number, signalLeft: number): string {
  if (step === 0) return 'The starting image shows the decoded noise from the seed.';
  const progress = step / total;
  const detail = progress <= 1 / 3
    ? 'large shapes and areas of colour may begin to show'
    : progress <= 2 / 3
      ? 'the shape and folds of the garment may be easier to see'
      : 'fine edges and threads may look clearer';
  return `At step ${step} of ${total}, the signal share is ${percent.format(signalLeft)}, and ${detail}.`;
}
