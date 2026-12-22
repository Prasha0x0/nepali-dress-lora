import type { Color, Vector3 } from 'three';

export type DressId = 'haku-patasi' | 'gunyu-cholo' | 'bakkhu';
export type PlaceId = 'courtyard' | 'trail' | 'terraces' | 'pass' | 'highland';
export type Detail = 0 | 1 | 2;

export interface Part {
  id: string;
  node: string;
  kind: 'garment' | 'ornament' | 'figure';
  en: string;
  ne: string | null;
  roman: string;
  sentence: string;
  hotspot: [number, number, number];
  explode: [number, number, number];
  view?: { azimuth?: number; distance?: number };
}

export interface Model {
  id: DressId;
  glb: string;
  lite: string;
  points: string;
  height: number;
  pointsCount: number;
  pointsBounds: { min: [number, number, number]; max: [number, number, number] };
  parts: Part[];
}

export interface LightRig {
  sky: Color;
  ground: Color;
  hemi: number;
  key: Color;
  keyFrom: Vector3;
  keyPower: number;
  rim: Color;
  rimFrom: Vector3;
  rimPower: number;
  fill: Color;
  fillPower: number;
  /** A soft warm light from the side of the visitor, low, so that it finds the face and the hands and not the ground. */
  soft: Color;
  softPower: number;
  env: number;
  exposure: number;
}

export interface Tier {
  id: 'high' | 'mid' | 'low';
  detail: Detail;
  dpr: number;
  shadows: boolean;
  lite: boolean;
  points: number;
  antialias: boolean;
  fps: number;
}
