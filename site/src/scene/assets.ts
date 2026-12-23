// Every file that the scene can load, with hashed names from the build.
import film from '../data/film-steps.json';
import manifest from '../data/models.json';
import type { DressId, Model, PlaceId } from './types';

const files = import.meta.glob<string>(
  ['../assets/models/*.glb', '../assets/models/*-path*.bin', '../assets/art/*.webp'],
  { query: '?url', import: 'default', eager: true },
);
const url = (path: string): string => {
  const u = files[`../assets/${path}`];
  if (!u) throw new Error(`Missing asset ${path}`);
  return u;
};

const steps = import.meta.glob<string>(
  ['../assets/film/steps/*.webp', '../assets/sequences/{s_haku_01,s_gunyu_08,s_bakkhu_08}/4.webp'],
  { query: '?url', import: 'default', eager: true },
);
/** Real saved steps for the three hanging cloths of the film: one run for each dress, and its finished picture. */
export const stepUrls: string[][] = film.runs.map((run) => film.steps.map((step, i) => {
  const u = steps[i < film.steps.length - 1 ? `../assets/film/steps/${run}-${step}.webp` : `../assets/sequences/${run}/${step}.webp`];
  if (!u) throw new Error(`Missing step ${step} of ${run}`);
  return u;
}));

export const MODELS = (manifest.models as unknown as Model[]);
export const model = (id: DressId): Model => MODELS.find((m) => m.id === id)!;
export const modelUrl = (m: Model, lite: boolean): string => url(`models/${lite ? m.lite : m.glb}`);
export const cloudUrl = (id: DressId, lite: boolean): string => url(`models/${id}-path${lite ? '-lite' : ''}.bin`);
export const artUrl = (id: PlaceId, small: boolean, tall: boolean): string => url(`art/${id}${tall ? '-tall' : small ? '-m' : ''}.webp`);
export const depthUrl = (id: PlaceId, tall: boolean): string => url(`art/${id}${tall ? '-tall' : ''}-depth.webp`);
