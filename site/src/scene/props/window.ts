import {
  AdditiveBlending, BoxGeometry, Color, CylinderGeometry, DoubleSide, Group,
  LatheGeometry, Mesh, MeshStandardMaterial, OctahedronGeometry, PlaneGeometry,
  Vector2,
} from 'three';
import {
  instances, part, release, seededRandom, surface, triangles,
} from './util';
import type { Part, PropOptions, StaticProp, Triple } from './util';

type WindowProp = StaticProp & { glow: Mesh; update(t: number): void };

function petal() {
  const v: number[] = [];
  const outline: readonly Triple[] = [
    [0, -.5, 0], [.42, -.25, 0], [.5, .02, 0], [.32, .25, 0],
    [0, .5, 0], [-.32, .25, 0], [-.5, .02, 0], [-.42, -.25, 0],
  ];
  for (let i = 0; i < outline.length; i++) {
    v.push(...outline[i]!, ...outline[(i + 1) % outline.length]!, 0, -.12, .5);
  }
  return triangles(v);
}

function archBand(inner: number, outer: number, depth: number, steps: number) {
  const v: number[] = [];
  for (let i = 0; i < steps; i++) {
    const a = Math.PI * i / steps, b = Math.PI * (i + 1) / steps;
    const point = (r: number, t: number, z: number): Triple =>
      [r * Math.cos(t), r * Math.sin(t), z];
    const quad = (p: Triple, q: Triple, r: Triple, s: Triple) =>
      v.push(...p, ...q, ...r, ...p, ...r, ...s);
    const ia = point(inner, a, depth), ib = point(inner, b, depth);
    const oa = point(outer, a, depth), ob = point(outer, b, depth);
    quad(ia, oa, ob, ib);
    quad(oa, point(outer, a, 0), point(outer, b, 0), ob);
    quad(ib, point(inner, b, 0), point(inner, a, 0), ia);
    quad(point(inner, b, 0), point(outer, b, 0), point(outer, a, 0), point(inner, a, 0));
  }
  return triangles(v);
}

export function createNewarWindow(opts: PropOptions): WindowProp {
  const d = opts.detail, group = new Group();
  group.name = 'Carved sal window';
  group.position.z = -1.86;
  const rand = seededRandom(5508), wood = surface('wood');
  const boxes: Part[] = [], beads: Part[] = [], leaves: Part[] = [], diamonds: Part[] = [];
  const walnut = new Color('#3a2318'), honey = new Color('#80543a');
  const tint = (v: number) => walnut.clone().lerp(honey, Math.min(1, v + rand() * .08));
  const beam = (x: number, y: number, z: number, w: number, h: number, depth: number,
    value: number, angle = 0) =>
    boxes.push(part([x, y, z], [w, h, depth], tint(value), [0, 0, angle]));

  // Five mitre lines. The face of each strip steps out of the previous rebate.
  const widths = [.045, .066, .041, .072, .05];
  let inset = 0;
  widths.forEach((width, k) => {
    const x = 1.1 + inset + width / 2;
    const lo = .15 - inset - width / 2, hi = 2.75 + inset + width / 2;
    const z = .045 + k * .019, depth = .21;
    for (const s of [-1, 1]) beam(s * x, 1.45, z, width, hi - lo - width, depth, .10 + .07 * (k % 3));
    for (const y of [lo, hi]) beam(0, y, z, 2 * x + width, width, depth, .10 + .07 * (k % 3));
    const spacing = (d === 0 ? .205 : d === 1 ? .136 : .10) * (k === 0 ? .82 : 1);
    const stamp = (px: number, py: number, rot: number, i: number) => {
      const set = k === 1 || k === 3 ? leaves : k === 0 ? beads : diamonds;
      const broad = k === 0 ? width * .78 : width * .92;
      const long = k === 0 ? broad : spacing * (k === 3 ? .89 : .66);
      const angle = rot + (k === 3 ? (i % 2 ? .38 : -.38) : k === 4 ? .32 : 0);
      set.push(part([px, py, z + depth / 2 + .002], [broad, long, .026],
        tint(k === 1 ? .55 : .39), [0, 0, angle]));
    };
    for (const s of [-1, 1]) {
      const n = Math.floor((hi - lo) / spacing), m = Math.floor(x * 2 / spacing);
      for (let i = 0; i < n; i++) stamp(s * x, lo + (i + .5) * (hi - lo) / n, s < 0 ? 0 : Math.PI, i);
      for (let i = 0; i < m; i++) stamp(-x + (i + .5) * 2 * x / m, s < 0 ? lo : hi, s * Math.PI / 2, i);
    }
    inset += width;
  });

  // The outer edges of the open wings turn back in depth.
  for (const s of [-1, 1]) {
    const x = s * 1.85, y = 1.43, halfW = .35, halfH = 1.15;
    const pitch = d === 0 ? .32 : d === 1 ? .225 : .18;
    for (const sign of [-1, 1]) {
      beam(x + sign * (halfW + .03), y, .015, .06, 2 * halfH + .14, .16, .20);
      beam(x, y + sign * (halfH + .032), .015, halfW * 2, .064, .16, .26);
    }
    for (const slope of [-1, 1]) {
      const count = Math.ceil((halfH + halfW) / pitch);
      for (let n = -count; n <= count; n++) {
        const c = n * pitch;
        const left = Math.max(-halfW, Math.min((-halfH - c) / slope, (halfH - c) / slope));
        const right = Math.min(halfW, Math.max((-halfH - c) / slope, (halfH - c) / slope));
        if (right <= left + .012) continue;
        const mid = (left + right) / 2;
        beam(x + mid, y + slope * mid + c, .045 + slope * .009, (right - left) * Math.SQRT2,
          .027, .027, .33, slope * Math.PI / 4);
      }
    }
    const rows = Math.ceil(halfH * 2 / pitch);
    for (let r = -rows; r <= rows; r++) {
      for (let c = -4; c <= 4; c++) {
        const px = c * pitch / 2, py = r * pitch / 2;
        if ((r + c) % 2 || Math.abs(px) > halfW - .014 || Math.abs(py) > halfH - .014) continue;
        beads.push(part([x + px, y + py, .081], [.048, .048, .03], tint(.65), [0, 0, Math.PI / 4]));
        if (d > 0) diamonds.push(part([x + px, y + py, .078], [.069, .069, .019], tint(.35)));
      }
    }

    const hinge = 2.28, angle = 1.10, w = .42;
    for (let j = 0; j < 4; j++) {
      const u = (j + .5) * w / 4;
      boxes.push(part([s * (hinge + u * Math.cos(angle)), y, u * Math.sin(angle)],
        [w / 4 - .003, 2.26, .051], tint(.11 + .03 * j), [0, -s * angle, 0]));
    }
    for (const py of [.43, 1.43, 2.43]) {
      boxes.push(part([s * (hinge + .5 * w * Math.cos(angle) - .033), py, .5 * w * Math.sin(angle) + .022],
        [w, .07, .044], tint(.4), [0, -s * angle, 0]));
    }
  }

  const profile = [
    [.092, .05], [.092, .14], [.069, .16], [.078, .19], [.075, .23],
    [.051, .27], [.049, .35], [.057, .38], [.045, .41], [.043, 2.32],
    [.061, 2.34], [.061, 2.39], [.047, 2.40], [.065, 2.44], [.092, 2.49],
    [.098, 2.55], [.084, 2.60], [.058, 2.63], [.059, 2.66], [.098, 2.69], [.098, 2.78],
  ];
  const column = new LatheGeometry(profile.map(([r, y]) => new Vector2(r!, y!)), 8 + 4 * d);
  instances(group, column, wood, [-1, 1].map(s =>
    part([1.44 * s, 0, .10], [1, 1, 1], tint(.30))), 'Turned posts');
  for (let i = 0; i < 4; i++) {
    beam(0, -.082 + i * .055, .03, 4.64 + i * .094, .055, .30 + i * .047, .11 + i * .065);
    beam(0, 2.81 + i * .079, .015, 4.58 + i * .20, .079, .30 + i * .056, .10 + i * .08);
  }

  const spring = 3.085, steps = 18 + 10 * d;
  for (const [inner, outer, depth, color] of [
    [.001, .89, .065, '#45291c'], [.84, .90, .122, '#69442d'],
    [.72, .75, .105, '#795139'], [.31, .355, .112, '#69422a'],
  ] as const) {
    const mat = surface('wood');
    mat.color.set(color);
    const mesh = new Mesh(archBand(inner, outer, depth, steps), mat);
    mesh.position.set(0, spring, .025);
    group.add(mesh);
  }
  const rays = 13 + d * 6;
  for (let i = 0; i < rays; i++) {
    const a = (i + .5) * Math.PI / rays;
    leaves.push(part([.55 * Math.cos(a), spring + .55 * Math.sin(a), .099],
      [.85 * .51 * Math.PI / rays, .36, .075], tint(.55), [0, 0, a - Math.PI / 2]));
    beads.push(part([.789 * Math.cos(a), spring + .789 * Math.sin(a), .113],
      [.035, .035, .029], tint(.65)));
  }
  for (let i = 0; i < 11; i++) {
    const a = Math.PI * (i + .5) / 11;
    leaves.push(part([.215 * Math.cos(a), spring + .215 * Math.sin(a), .128],
      [.077, .16, .057], tint(.61), [0, 0, a - Math.PI / 2]));
  }
  const boss = new CylinderGeometry(.154, .167, .045, steps);
  instances(group, boss, wood, [part([0, spring + .013, .165], [1, 1, 1],
    '#986746', [Math.PI / 2, 0, 0])], 'Sun disc');

  instances(group, new BoxGeometry(), wood, boxes, 'Joinery and lattice');
  instances(group, new OctahedronGeometry(.5), wood, diamonds, 'Lozenge cuts');
  instances(group, new OctahedronGeometry(.5), wood, beads, 'Beads and flower bosses');
  instances(group, petal(), wood, leaves, 'Lotus carving');

  const light = new MeshStandardMaterial({
    color: '#663619', emissive: '#ffac62', emissiveIntensity: .73,
    roughness: 1, transparent: true, opacity: .59, depthWrite: false,
    blending: AdditiveBlending, side: DoubleSide,
  });
  light.onBeforeCompile = shader => {
    shader.vertexShader = shader.vertexShader.replace('#include <common>',
      '#include <common>\nvarying vec2 lampUv;').replace('#include <begin_vertex>',
      '#include <begin_vertex>\nlampUv = uv;');
    shader.fragmentShader = shader.fragmentShader.replace('#include <common>',
      '#include <common>\nvarying vec2 lampUv;').replace('#include <color_fragment>', `
      #include <color_fragment>
      vec2 p = (lampUv-vec2(.5,.40))*vec2(1.5,2.6);
      float edge = smoothstep(0.,.09,min(min(lampUv.x,1.-lampUv.x),min(lampUv.y,1.-lampUv.y)));
      diffuseColor.a *= edge*(.09+.88*exp(-3.6*dot(p,p)));`);
  };
  const glow = instances(group, new PlaneGeometry(.70, 2.30), light,
    [-1, 1].map(s => part([1.85 * s, 1.43, -.065], [1, 1, 1], 0xffffff)), 'Lamplight');
  return {
    group, glow,
    update(t) { light.emissiveIntensity = .73 + .018 * Math.sin(2.1 * t) + .011 * Math.sin(3.7 * t + .6); },
    dispose() { release(group); },
  };
}
