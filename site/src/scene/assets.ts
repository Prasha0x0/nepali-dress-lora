// Every file that the scene can load, with hashed names from the build.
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

export const MODELS = (manifest.models as unknown as Model[]);
export const model = (id: DressId): Model => MODELS.find((m) => m.id === id)!;
export const modelUrl = (m: Model, lite: boolean): string => url(`models/${lite ? m.lite : m.glb}`);
export const cloudUrl = (id: DressId, lite: boolean): string => url(`models/${id}-path${lite ? '-lite' : ''}.bin`);
export const artUrl = (id: PlaceId, small: boolean, tall: boolean): string => url(`art/${id}${tall ? '-tall' : small ? '-m' : ''}.webp`);
export const depthUrl = (id: PlaceId, tall: boolean): string => url(`art/${id}${tall ? '-tall' : ''}-depth.webp`);
