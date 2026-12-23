// A shot is everything that one picture needs. The scroll makes shots, and the film makes shots.
// The world only paints them, so both use the same canvas, the same places and the same dresses.
import type { DressId, PlaceId } from './types';

/** One dress in the picture: as points, as cloth, or as both while it changes. */
export interface Figure {
  /** 0 is noise, 1 is the finished dress. */
  form: number;
  /** How much of the cloth model shows. */
  mesh: number;
  /** How much of the points shows. */
  cloud: number;
  /** How far the loose points spread. */
  spread: number;
  x: number;
  yaw: number;
  cloudYaw: number;
  /** 1 makes a dress of stitches, without the cloth model. */
  stitch: number;
}

export interface Shot {
  from: PlaceId;
  to: PlaceId | null;
  /** 0 is the first place, 1 is the next place. */
  mix: number;
  /** Light of the painting. */
  dim: number;
  /** Light on the dress. */
  light: number;
  /** Softness of the painting, for a near view of the cloth. */
  blur: number;
  /** The camera looks at this point from this distance. */
  fx: number; fy: number; fz: number;
  pitch: number;
  dist: number;
  /** Where that point is on the screen, in CSS pixels from the middle. */
  dx: number; dy: number;
  /** Where the camera stands in the painting. */
  bx: number; by: number; bz: number;
  /** The carved window in front of the courtyard. */
  window: boolean;
  windowZ: number;
  /** The stone seat and the other things of the place, 0 to 1. */
  props: number;
  /** Snow and motes, 0 to 1. */
  air: number;
  /** The form of the dress that throws the shadow. 0 is no shadow. */
  shadow: number;
  figures: [Figure, Figure, Figure];
  /** Long loose threads around the figure, and how far they are wound into it. */
  strands: number;
  gather: number;
  gatherX: number;
  dress: DressId;
  /** The three hanging cloths. */
  cloth: number;
  /** The saved step of each cloth, 0 to 3. */
  steps: [number, number, number];
  /** How far the cloths are unravelled. */
  fray: number;
  gap: number;
  /** Moves the painting up on the screen, as a part of the height. */
  lift: number;
}

const figure = (): Figure => ({ form: 0, mesh: 0, cloud: 0, spread: 1.1, x: 0, yaw: 0, cloudYaw: 0, stitch: 0 });

export const newShot = (): Shot => ({
  from: 'courtyard', to: null, mix: 0, dim: 1, light: 1, blur: 0,
  fx: 0, fy: 0.9, fz: 0, pitch: 0, dist: 4, dx: 0, dy: 0, bx: 0, by: 0, bz: 0,
  window: false, windowZ: 0, props: 1, air: 1, shadow: 0,
  figures: [figure(), figure(), figure()],
  strands: 0, gather: 0, gatherX: 0, dress: 'haku-patasi',
  cloth: 0, steps: [0, 0, 0], fray: 0, gap: 1.12, lift: 0,
});
