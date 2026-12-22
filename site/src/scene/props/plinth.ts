import {
  BoxGeometry, Color, CylinderGeometry, Group, Mesh, MeshStandardMaterial, RingGeometry,
} from 'three';
import { instances, part, release, seededRandom, slab, surface, triangles } from './util';
import type { Part, PropOptions, StaticProp, Triple } from './util';

export type PlinthKind = 'brick' | 'earth' | 'snow';

function lotus() {
  // The tip and root meet the seat. Two planes catch the light along the spine.
  const root: Triple = [0, 0, -.5], tip: Triple = [0, .03, .5];
  const l: Triple = [-.49, .25, -.06], r: Triple = [.49, .25, -.06];
  const ridge: Triple = [0, .50, -.16];
  return triangles([...root, ...l, ...ridge, ...ridge, ...l, ...tip,
    ...root, ...ridge, ...r, ...ridge, ...tip, ...r]);
}

function paving(group: Group, d: number) {
  const rand = seededRandom(5532);
  const clay = surface('stone');
  clay.transparent = true;
  clay.depthWrite = false;
  const finish = clay.onBeforeCompile.bind(clay);
  clay.customProgramCacheKey = () => 'courtyard-paving-3';
  clay.onBeforeCompile = (shader, renderer) => {
    finish(shader, renderer);
    shader.vertexShader = shader.vertexShader.replace('#include <common>',
      '#include <common>\nvarying vec2 brickPoint;')
      .replace('#include <project_vertex>',
        'brickPoint = propPlaced.xz;\n#include <project_vertex>');
    shader.fragmentShader = shader.fragmentShader.replace('#include <common>',
      '#include <common>\nvarying vec2 brickPoint;')
      .replace('#include <alphamap_fragment>', `#include <alphamap_fragment>
        float brickRadius = length(brickPoint);
        diffuseColor.a *= 1.-smoothstep(2.19,3.,brickRadius);
        if(diffuseColor.a < .003) discard;`);
  };
  const bricks: Part[] = [];
  const cell = .112, n = Math.ceil(3.2 / cell);
  const umber = new Color('#834638'), red = new Color('#b87656');
  const turn = Math.PI / 4, c = Math.cos(turn), s = Math.sin(turn);
  for (let row = -n; row <= n; row++) {
    for (let k = -n; k <= n; k++) {
      const first = row + 4 * k;
      for (let direction = 0; direction < 2; direction++) {
        // Two dominoes per four-cell repeat. Offset each course by one cell.
        const u = cell * (first + (direction ? 3.5 : 1));
        const v = cell * (row + (direction ? 1 : .5));
        const radius = Math.hypot(u, v);
        if (radius > 3.14 || radius < 1.00) continue;
        bricks.push(part([u * c + v * s, -.030 - rand() * .0018, v * c - u * s],
          [2 * cell - .005, .033, cell - .005],
          umber.clone().lerp(red, rand() * .85), [0, turn + direction * Math.PI / 2, 0]));
      }
    }
  }
  const mesh = instances(group, new BoxGeometry(), clay, bricks, 'Herringbone pavers');
  mesh.renderOrder = 2;

  const mortar = new MeshStandardMaterial({ color: '#886e5b', roughness: 1, transparent: true, depthWrite: false });
  mortar.onBeforeCompile = shader => {
    shader.vertexShader = shader.vertexShader.replace('#include <common>',
      '#include <common>\nvarying vec2 mortarPoint;').replace('#include <begin_vertex>',
      '#include <begin_vertex>\nmortarPoint = position.xy;');
    shader.fragmentShader = shader.fragmentShader.replace('#include <common>',
      '#include <common>\nvarying vec2 mortarPoint;').replace('#include <alphamap_fragment>',
      '#include <alphamap_fragment>\ndiffuseColor.a *= 1.-smoothstep(2.19,3.,length(mortarPoint));');
  };
  const bed = new Mesh(new RingGeometry(1.06, 3.01, 64 + d * 16), mortar);
  bed.name = 'Paver joints';
  bed.rotation.x = -Math.PI / 2;
  bed.position.y = -.035;
  bed.renderOrder = 1;
  group.add(bed);
}

export function createPlinth(kind: PlinthKind, { detail }: PropOptions): StaticProp {
  const group = new Group(), rock = surface('stone');
  group.name = `${kind} dress plinth`;
  const rand = seededRandom(99381), sides = 64 + detail * 16;
  function course(bottom: number, top: number, low: number, high: number, color: string) {
    const geom = new CylinderGeometry(high, low, top - bottom, sides);
    instances(group, geom, rock, [part([0, (bottom + top) / 2, 0], [1, 1, 1], color)], 'Dressed course');
  }
  if (kind === 'brick') {
    paving(group, detail);
    course(-.119, -.082, 1.12, 1.16, '#70685d');
    course(-.082, -.064, 1.16, 1.13, '#938777');
    course(-.064, -.035, 1.126, 1.133, '#81796e');
    course(-.035, -.025, 1.133, 1.15, '#a19684');
    course(-.025, -.013, 1.15, 1.15, '#817b70');
    course(-.013, -.011, 1.15, 1.135, '#a29887');
    course(-.011, 0, .991, .973, '#908a80');
    const leaves: Part[] = [];
    const n = 52 + detail * 6;
    for (let i = 0; i < n; i++) {
      const a = i * 2 * Math.PI / n;
      leaves.push(part([1.058 * Math.sin(a), -.0108, 1.058 * Math.cos(a)],
        [5.9 / n, .017, .147], new Color('#a39a89').lerp(new Color('#857c70'), rand() * .6), [0, a, 0]));
    }
    instances(group, lotus(), rock, leaves, 'Lotus seat');
  } else {
    const snow = kind === 'snow';
    course(-.116, -.071, 1.09, 1.146, snow ? '#b8c5cb' : '#85684e');
    course(-.071, -.032, 1.146, 1.096, snow ? '#d8e2e4' : '#9e8061');
    const ledge = slab(snow ? 85 : 903, 22 + detail * 5);
    instances(group, ledge, rock, [part([0, -.041, 0], [2.18, .082, 2.11],
      snow ? '#858e94' : '#969184', [0, .41, 0])], 'Flat standing stone');
    const rim: Part[] = [];
    const n = snow ? 32 : 47;
    for (let i = 0; i < n; i++) {
      const a = (i + rand() * .58) * 2 * Math.PI / n, r = 1.016 + rand() * .062;
      const w = snow ? .13 + rand() * .15 : .028 + rand() * .063;
      rim.push(part([r * Math.sin(a), snow ? -.034 : -.030, r * Math.cos(a)],
        [w, snow ? .048 : .019, w * (.49 + rand() * .27)],
        snow ? new Color('#e9edf0').lerp(new Color('#c6d2d8'), rand() * .5)
          : new Color('#977f65').lerp(new Color('#b3a08a'), rand() * .68), [0, a, 0]));
    }
    instances(group, slab(761, 8 + detail), rock, rim, snow ? 'Snow at the rim' : 'Grit in packed earth');
  }
  return { group, dispose() { release(group); } };
}
