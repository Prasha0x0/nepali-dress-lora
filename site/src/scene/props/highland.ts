import {
  Color, CylinderGeometry, DoubleSide, Group, Matrix4, MeshStandardMaterial,
  PlaneGeometry, Quaternion, Vector3,
} from 'three';
import { instances, part, release, seededRandom, slab, surface } from './util';
import type { Part, PropOptions, WindProp } from './util';

const dyes = ['#576c97', '#e2d9c5', '#ae5a50', '#638474', '#cfaf61'] as const;

function cordSegment(a: Vector3, b: Vector3, radius: number, color: string): Part {
  const line = b.clone().sub(a);
  const length = line.length();
  return {
    color,
    matrix: new Matrix4().compose(a.clone().lerp(b, .5),
      new Quaternion().setFromUnitVectors(new Vector3(0, 1, 0), line.normalize()),
      new Vector3(radius, length, radius)),
  };
}

export function createHighland({ detail }: PropOptions): WindProp {
  const group = new Group(), rand = seededRandom(4817);
  group.name = 'High pass';
  const time = { value: 0 }, gust = { value: .48 };
  const cloth = new MeshStandardMaterial({ roughness: .97, side: DoubleSide });
  cloth.onBeforeCompile = shader => {
    shader.uniforms.flagSeconds = time;
    shader.uniforms.flagWind = gust;
    shader.vertexShader = shader.vertexShader.replace('#include <common>', `#include <common>
      uniform float flagSeconds;
      uniform float flagWind;
      varying vec2 flagUv;
      vec3 flagFold(vec3 p, vec2 st, float id) {
        float drop = 1.-st.y;
        float phase = 1.94*flagSeconds + id*1.31 + 4.1*st.x + 2.35*drop;
        float ripple = sin(phase) + .27*sin(phase*1.78 + 3.1*drop);
        p.z += drop*(.12 + flagWind*(.19+.18*ripple) + .085*ripple);
        p.x += drop*drop*(.047*sin(.74*phase) + .065*flagWind);
        p.y += drop*drop*(.025+.029*ripple+.065*flagWind);
        return p;
      }`)
      .replace('#include <beginnormal_vertex>', `#include <beginnormal_vertex>
        float flagId = float(gl_InstanceID);
        vec3 flagP = flagFold(position,uv,flagId);
        vec3 flagT = flagFold(position+vec3(.001,0.,0.),uv+vec2(.001,0.),flagId)-flagP;
        vec3 flagB = flagFold(position+vec3(0.,.001,0.),uv+vec2(0.,.001),flagId)-flagP;
        objectNormal = normalize(cross(flagT,flagB));`)
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nflagUv = uv;\ntransformed = flagP;');
    shader.fragmentShader = shader.fragmentShader.replace('#include <common>', `#include <common>
      varying vec2 flagUv;
      float flagLine(float p,float width) {
        float aa = max(fwidth(p),.0001);
        return 1.-smoothstep(width,width+aa,abs(p));
      }`).replace('#include <color_fragment>', `#include <color_fragment>
        vec2 st = flagUv;
        vec2 yarn = st*vec2(86.,112.);
        vec2 visible = 1.-smoothstep(vec2(.14),vec2(.48),fwidth(yarn));
        vec2 weave = cos(6.2831853*yarn)*visible;
        vec2 edge = min(st,1.-st);
        float border = flagLine(min(edge.x,edge.y)-.085,.007)
                     + flagLine(min(edge.x,edge.y)-.114,.003);
        vec2 centre = st-vec2(.5,.55);
        float seal = flagLine(abs(centre.x)*.78+abs(centre.y)-.147,.008);
        vec2 cell = fract(st*vec2(6.,9.))-.5;
        float dash = (1.-smoothstep(.20,.31,abs(cell.x)))*
          flagLine(cell.y+.3*cell.x,.052)*step(.16,edge.x)*step(.16,edge.y)*
          smoothstep(.18,.25,length(centre));
        diffuseColor.rgb *= .987+.013*(weave.x+weave.y)-.17*clamp(border+seal+dash,0.,1.);
        diffuseColor.rgb += vec3(.012,.010,.007)*smoothstep(.32,.495,abs(centre.x));`);
  };

  const flags: Part[] = [], rope: Part[] = [], poles: Part[] = [];
  for (let line = 0; line < 2; line++) {
    const length = line === 0 ? 8.6 : 9.3, span = length / 2;
    const sagScale = line === 0 ? 9.5 : 11.9;
    const at = (x: number) => new Vector3(x,
      (line === 0 ? 2.46 : 3.02) + sagScale * (Math.cosh(x / sagScale) - 1)
        + x * (line === 0 ? -.13 : .12),
      (line === 0 ? -2.8 : -4.15) + x * (line === 0 ? .15 : -.11));
    const n = 25 + detail * 5;
    for (let i = 0; i < n; i++) {
      const a = at(-span + length * i / n), b = at(-span + length * (i + 1) / n);
      rope.push(cordSegment(a, b, .008, '#796c59'));
      const mid = a.clone().lerp(b, .5), dir = b.clone().sub(a);
      const h = .28 + .14 * rand();
      // Plane's upper edge lies along the cord, with a narrow gap at each knot.
      const along = dir.clone().normalize();
      const front = new Vector3().crossVectors(along, new Vector3(0, 1, 0)).normalize();
      const up = new Vector3().crossVectors(front, along);
      const basis = new Matrix4().makeBasis(along, up, front);
      flags.push({
        color: new Color(dyes[i % dyes.length]!).lerp(new Color('#c2beb1'), .04 + rand() * .14),
        matrix: basis.scale(new Vector3(dir.length() * (.79 + rand() * .12), h, h)).setPosition(mid),
      });
    }
    for (const s of [-1, 1]) {
      const top = at(s * span);
      const foot = new Vector3(top.x - s * .11, -.04, top.z + .09);
      poles.push(cordSegment(foot, top.clone().add(new Vector3(0, .14, 0)), .046, '#685745'));
      const tip = top.clone().add(new Vector3(0, .057, 0));
      rope.push(cordSegment(top, tip, .055, '#89775e'));
    }
  }
  const clothGeo = new PlaneGeometry(1, 1, 4 + detail * 2, 4 + detail * 2);
  clothGeo.translate(0, -.5, 0);
  const sheets = instances(group, clothGeo, cloth, flags, 'Printed lungta');
  if (sheets.boundingSphere) sheets.boundingSphere.radius += .35;
  instances(group, new CylinderGeometry(1, 1, 1, 5), surface('stone'), rope, 'Cord and lashings');
  instances(group, new CylinderGeometry(.77, 1, 1, 8), surface('wood'), poles, 'Timber poles');

  const blocks: Part[][] = [[], [], []], caps: Part[] = [];
  const slate = new Color('#515b60'), mica = new Color('#98998f');
  for (const s of [-1, 1]) {
    for (let course = 0; course < 3; course++) {
      for (let i = 0; i < 11; i++) {
        const z = 1.1 - i * .46 + (course % 2) * .23;
        const x = s * (2.83 + .13 * Math.sin(z * .91) - z * .08);
        const w = .61 - course * .054 + rand() * .08;
        const h = .14 + rand() * .048;
        const y = .055 + course * .14;
        const angle = .5 * (rand() - .5);
        blocks[(course + i) % 3]!.push(part([x, y, z], [w, h, .56 + rand() * .13],
          slate.clone().lerp(mica, rand() * .74), [0, angle, 0]));
        if (course === 2 && rand() > .14) caps.push(part([x, y + h * .45, z],
          [w * .89, .045 + .027 * rand(), .55], '#e2e8e9', [0, angle, 0]));
      }
    }
  }
  let level = -.015;
  for (let i = 0; i < 6; i++) {
    const w = .64 * Math.pow(.79, i), h = w * .32;
    blocks[i % 3]!.push(part([-2.03 + .016 * Math.sin(i), level + h / 2, -.95 + .018 * i],
      [w, h, w * .88], slate.clone().lerp(mica, .28 + rand() * .55), [0, rand() * 3, 0]));
    level += h * .96;
  }
  caps.push(part([-2.04, level + .009, -.86], [.17, .027, .14], '#ecf0ef'));
  const rock = surface('stone');
  blocks.forEach((stones, i) => instances(group, slab(703 + i, 7 + detail), rock, stones, 'Split slate'));
  instances(group, slab(905, 8 + detail), rock, caps, 'Remnant snow');
  return {
    group,
    update(t, wind) { time.value = t; gust.value = Math.min(1.6, Math.max(0, wind)); },
    dispose() { release(group); },
  };
}
