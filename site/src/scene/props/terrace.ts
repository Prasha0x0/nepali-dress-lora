import {
  Color, CylinderGeometry, DoubleSide, Group, MeshStandardMaterial, Vector3,
} from 'three';
import { instances, mergeColored, part, release, seededRandom, slab, surface, triangles } from './util';
import type { ColoredGeometry, Part, PropOptions, Triple, WindProp } from './util';

function grassClump(seed: number, blades: number) {
  const rand = seededRandom(seed), v: number[] = [], rgb: number[] = [];
  const base = new Color('#556035'), mid = new Color('#909854'), tip = new Color('#c0b96d');
  for (let i = 0; i < blades; i++) {
    const a = i * 2.39996 + rand() * .4;
    const r = .04 * Math.sqrt(rand()), x = Math.cos(a) * r, z = Math.sin(a) * r;
    const h = .085 + .13 * rand(), lean = .035 + .09 * rand(), w = .006 + .007 * rand();
    const dx = Math.cos(a), dz = Math.sin(a);
    const l: Triple = [x - dz * w, 0, z + dx * w];
    const rr: Triple = [x + dz * w, 0, z - dx * w];
    const u: Triple = [x + dx * lean * .3 - dz * w * .62, h * .63, z + dz * lean * .3 + dx * w * .62];
    const b: Triple = [x + dx * lean * .3 + dz * w * .62, h * .63, z + dz * lean * .3 - dx * w * .62];
    const peak: Triple = [x + dx * lean, h, z + dz * lean];
    v.push(...l, ...rr, ...b, ...l, ...b, ...u, ...u, ...b, ...peak);
    for (const c of [base, base, mid, base, mid, mid, mid, mid, tip]) rgb.push(c.r, c.g, c.b);
  }
  const g = triangles(v);
  g.setAttribute('color', g.getAttribute('position').clone());
  g.getAttribute('color').array.set(rgb);
  return g;
}

function flower(marigold: boolean, layers: number) {
  const stem = new CylinderGeometry(.0019, .0031, .20, 5);
  const blade = triangles([0, 0, 0, .011, .025, .008, 0, .054, .018,
    0, 0, 0, 0, .054, .018, -.010, .026, .01]);
  const corolla: number[] = [];
  const ringCount = marigold ? layers + 2 : 1;
  for (let j = 0; j < ringCount; j++) {
    const n = marigold ? 11 - j : 6;
    const radius = (marigold ? .029 : .019) * (1 - j * .17);
    for (let i = 0; i < n; i++) {
      const a = i * 2 * Math.PI / n + j * 1.7;
      const point = (angle: number, r: number, h: number): Triple =>
        [Math.cos(angle) * r, .20 + h + j * .004, Math.sin(angle) * r];
      const foot = point(a, radius * .14, -.003);
      const l = point(a - 1.8 / n, radius * .91, .004);
      const r = point(a + 1.8 / n, radius * .91, .004);
      const crown = point(a, radius, .008 + .0015 * Math.cos(i * 3));
      const fold = point(a, radius * .54, .006);
      corolla.push(...foot, ...l, ...fold, ...foot, ...fold, ...r,
        ...l, ...crown, ...fold, ...fold, ...crown, ...r);
    }
  }
  const petals = triangles(corolla), heart = slab(2871, 7);
  const pieces: ColoredGeometry[] = [
    { geometry: stem, ...part([0, .10, 0], [1, 1, 1], '#63703c') },
    { geometry: petals, ...part([0, 0, 0], [1, 1, 1], marigold ? '#ed9c30' : '#e7d5b1') },
    { geometry: heart, ...part([0, .208 + (ringCount - 1) * .004, 0],
      [.013, .007, .013], marigold ? '#e9b347' : '#c39d48') },
  ];
  for (let i = 0; i < 4; i++) {
    pieces.push({ geometry: blade, ...part([0, .043 + i * .031, 0], [1, 1, 1],
      '#748045', [.66, 1.8 * i, .5 * Math.cos(i)]) });
  }
  const g = mergeColored(pieces);
  for (const source of [stem, blade, petals, heart]) source.dispose();
  return g;
}

export function createTerrace({ detail }: PropOptions): WindProp {
  const group = new Group(), rand = seededRandom(76184);
  group.name = 'Flowering terrace';
  const time = { value: 0 }, breeze = { value: .5 };
  const foliage = new MeshStandardMaterial({ roughness: .93, vertexColors: true, side: DoubleSide });
  foliage.onBeforeCompile = shader => {
    shader.uniforms.terraceTime = time;
    shader.uniforms.terraceWind = breeze;
    shader.vertexShader = shader.vertexShader.replace('#include <common>', `#include <common>
      uniform float terraceTime;
      uniform float terraceWind;`).replace('#include <begin_vertex>', `#include <begin_vertex>
      vec2 bed = instanceMatrix[3].xz;
      float beat = sin(terraceTime*1.55+bed.x*2.1-bed.y*.88)
                  + .34*sin(terraceTime*2.73+bed.y*2.16);
      vec3 axisX = normalize(instanceMatrix[0].xyz);
      vec3 axisZ = normalize(instanceMatrix[2].xyz);
      vec3 drift = vec3(.76,0.,.28);
      transformed.xz += position.y*position.y*(.22+terraceWind*.86)*beat*
                        vec2(dot(axisX,drift),dot(axisZ,drift));`);
  };

  const clumps: Part[][] = [[], [], []], gold: Part[] = [], wild: Part[] = [];
  const shoots = 160 + detail * 115;
  const dry = new Color('#e4c590'), cool = new Color('#acc3a4');
  for (const s of [-1, 1]) {
    for (let i = 0; i < shoots; i++) {
      const front = Math.sqrt(rand()), edge = Math.sqrt(rand());
      const x = s * (1.61 + edge * 2.10), z = -2.75 + 4.95 * front;
      const scale = .65 + rand() * .58;
      clumps[i % 3]!.push(part([x, -.005, z], [scale, scale, scale],
        cool.clone().lerp(dry, rand()), [0, rand() * Math.PI * 2, 0]));
    }
    for (let i = 0; i < 9 + detail * 5; i++) {
      const patch = new Vector3(s * (1.78 + Math.sqrt(rand()) * 1.52), 0, -.97 + 3 * Math.sqrt(rand()));
      const isGold = i % 3 === 0;
      const heads = isGold ? 6 + detail * 2 : 4 + detail;
      for (let j = 0; j < heads; j++) {
        const a = 2.39996 * j + i, r = .19 * Math.sqrt(rand());
        const h = .63 + rand() * .67;
        (isGold ? gold : wild).push(part([patch.x + r * Math.cos(a), 0, patch.z + r * Math.sin(a)],
          [h, h, h], isGold ? new Color('#fff4d4').lerp(new Color('#f9aa6e'), rand()) : '#f3f1e3',
          [0, a, .09 * Math.sin(a)]));
      }
    }
  }
  clumps.forEach((batch, i) => {
    const mesh = instances(group, grassClump(502 + i, 5 + detail * 2), foliage, batch, 'Grasses');
    if (mesh.boundingSphere) mesh.boundingSphere.radius += .12;
  });
  for (const isGold of [false, true]) {
    const mesh = instances(group, flower(isGold, detail), foliage, isGold ? gold : wild,
      isGold ? 'Marigolds' : 'Field flowers');
    if (mesh.boundingSphere) mesh.boundingSphere.radius += .12;
  }

  const stone = surface('stone'), blocks: Part[][] = [[], []];
  for (const s of [-1, 1]) {
    for (let row = 0; row < 2; row++) {
      for (let i = 0; i < 14; i++) {
        const z = -3.8 + i * .43 + row * .215;
        const x = s * (3.83 - .13 * z + .10 * Math.sin(z * 1.8));
        blocks[i % 2]!.push(part([x, .048 + row * .112, z],
          [.51 - row * .05, .13 + rand() * .037, .53 + rand() * .11],
          new Color('#65624f').lerp(new Color('#ada284'), rand() * .68), [0, rand() * .39, 0]));
      }
    }
  }
  blocks.forEach((batch, i) => instances(group, slab(714 + i, 8 + detail), stone, batch, 'Fieldstone edging'));
  return {
    group,
    update(t, wind) { time.value = t; breeze.value = Math.max(0, Math.min(1.6, wind)); },
    dispose() { release(group); },
  };
}
