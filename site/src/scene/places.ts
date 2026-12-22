// The places on the path: painted plate, light, fog and thread colours.
import { Color, Vector3 } from 'three';
import type { LightRig, PlaceId } from './types';

export interface Place {
  id: PlaceId;
  /** Vertical position of the horizon in the painting, 0 is the bottom. */
  horizon: number;
  fog: Color;
  /** Colour of the drifting mist, sRGB. */
  mist: Color;
  mistAmount: number;
  /** Strength of the lamp flicker in warm bright pixels. */
  lamps: number;
  snow: number;
  motes: number;
  light: LightRig;
  thread: [Color, Color, Color];
}

const c = (hex: string) => new Color(hex);
const v = (x: number, y: number, z: number) => new Vector3(x, y, z);

export const PLACES: Record<PlaceId, Place> = {
  courtyard: {
    id: 'courtyard', horizon: 0.42, fog: c('#2a2438'), mist: c('#6d5a78'), mistAmount: 0.16, lamps: 0.5, snow: 0, motes: 0.7,
    light: {
      sky: c('#b0a8c0'), ground: c('#5a3222'), hemi: 1.15,
      key: c('#ffe6c8'), keyFrom: v(-2.6, 3.0, 3.2), keyPower: 3.4,
      rim: c('#a9b4ff'), rimFrom: v(2.8, 3.2, -2.6), rimPower: 3.4,
      fill: c('#e8dcdc'), fillPower: 1.1, soft: c('#ffdfc0'), softPower: 0.5, env: 0.55, exposure: 1.08,
    },
    thread: [c('#1a1719'), c('#231d20'), c('#a62b22')],
  },
  trail: {
    id: 'trail', horizon: 0.5, fog: c('#cbb3a8'), mist: c('#f2d5c2'), mistAmount: 0.34, lamps: 0, snow: 0, motes: 0.5,
    light: {
      sky: c('#f3d9cf'), ground: c('#66705a'), hemi: 1.4, key: c('#ffd9b0'), keyFrom: v(-3, 3, 2), keyPower: 2.6,
      rim: c('#ffe9d0'), rimFrom: v(2, 3, -3), rimPower: 2, fill: c('#ffffff'), fillPower: 0.4, soft: c('#ffe6cf'), softPower: 0.3, env: 0.7, exposure: 1.02,
    },
    thread: [c('#b3241d'), c('#d8362a'), c('#f2c230')],
  },
  terraces: {
    id: 'terraces', horizon: 0.5, fog: c('#cfe0e6'), mist: c('#eef6f6'), mistAmount: 0.24, lamps: 0, snow: 0, motes: 0.35,
    light: {
      sky: c('#cfe5f5'), ground: c('#8a8a52'), hemi: 1.5, key: c('#fff0d2'), keyFrom: v(-3.4, 3.6, 2.4), keyPower: 3.3,
      rim: c('#fff7e4'), rimFrom: v(2.6, 2.8, -3), rimPower: 2.2, fill: c('#dfeeff'), fillPower: 0.5, soft: c('#fff0de'), softPower: 0.25, env: 0.8, exposure: 1.0,
    },
    thread: [c('#b3241d'), c('#d8362a'), c('#f2c230')],
  },
  pass: {
    id: 'pass', horizon: 0.5, fog: c('#7d86a6'), mist: c('#c9c6dc'), mistAmount: 0.4, lamps: 0, snow: 0.35, motes: 0,
    light: {
      sky: c('#b6bfe0'), ground: c('#5d6470'), hemi: 1.3, key: c('#ffe2bd'), keyFrom: v(-3, 3, 2), keyPower: 2.2,
      rim: c('#cfd8ff'), rimFrom: v(2, 3, -3), rimPower: 2, fill: c('#ffffff'), fillPower: 0.4, soft: c('#ffe6cf'), softPower: 0.4, env: 0.6, exposure: 1,
    },
    thread: [c('#1f3366'), c('#2a4688'), c('#d9c07a')],
  },
  highland: {
    id: 'highland', horizon: 0.42, fog: c('#5a74a8'), mist: c('#a9bfe6'), mistAmount: 0.26, lamps: 0.35, snow: 1, motes: 0,
    light: {
      sky: c('#9fb8ee'), ground: c('#a9bbe0'), hemi: 1.55, key: c('#ffe0c0'), keyFrom: v(-2.8, 2.6, 3.4), keyPower: 2.4,
      rim: c('#b9d0ff'), rimFrom: v(2.8, 3.4, -2.6), rimPower: 3.2, fill: c('#cddcff'), fillPower: 0.6, soft: c('#ffdfc4'), softPower: 0.5, env: 0.7, exposure: 1.06,
    },
    thread: [c('#1f3366'), c('#2a4688'), c('#d9c07a')],
  },
};

export function mixRig(a: LightRig, b: LightRig, t: number, out: LightRig): LightRig {
  for (const k of ['sky', 'ground', 'key', 'rim', 'fill', 'soft'] as const) out[k].lerpColors(a[k], b[k], t);
  for (const k of ['keyFrom', 'rimFrom'] as const) out[k].lerpVectors(a[k], b[k], t);
  for (const k of ['hemi', 'keyPower', 'rimPower', 'fillPower', 'softPower', 'env', 'exposure'] as const) out[k] = a[k] + (b[k] - a[k]) * t;
  return out;
}

export function cloneRig(a: LightRig): LightRig {
  return { ...a, sky: a.sky.clone(), ground: a.ground.clone(), key: a.key.clone(), rim: a.rim.clone(), fill: a.fill.clone(), soft: a.soft.clone(), keyFrom: a.keyFrom.clone(), rimFrom: a.rimFrom.clone() };
}
