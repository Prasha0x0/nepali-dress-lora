import {
  BufferGeometry, Color, Euler, Float32BufferAttribute, Group, InstancedMesh,
  Matrix4, Mesh, MeshStandardMaterial, Quaternion, Vector3,
} from 'three';
import type { ColorRepresentation, Material } from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

export type Detail = 0 | 1 | 2;
export type PropOptions = { detail: Detail };
export type StaticProp = { group: Group; dispose(): void };
export type WindProp = StaticProp & { update(t: number, wind: number): void };
export type Random = () => number;
export type Triple = readonly [number, number, number];
export type Part = {
  matrix: Matrix4;
  color: ColorRepresentation;
};
export type ColoredGeometry = Part & { geometry: BufferGeometry };

export function seededRandom(seed: number): Random {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let n = Math.imul(state ^ (state >>> 15), state | 1);
    n ^= n + Math.imul(n ^ (n >>> 7), n | 61);
    return ((n ^ (n >>> 14)) >>> 0) / 4294967296;
  };
}

export function part(
  position: Triple, scale: Triple, color: ColorRepresentation,
  rotation: Triple = [0, 0, 0],
): Part {
  return {
    matrix: new Matrix4().compose(
      new Vector3(...position),
      new Quaternion().setFromEuler(new Euler(...rotation)),
      new Vector3(...scale),
    ),
    color,
  };
}

/** Source geometries remain the caller's property. Output uses triangle soup,
 * linear RGB and a common position/normal/color layout. */
export function mergeColored(parts: readonly ColoredGeometry[]): BufferGeometry {
  if (!parts.length) throw new Error('Cannot merge an empty prop');
  const copies: BufferGeometry[] = [];
  try {
    for (const item of parts) {
      const g = item.geometry.index ? item.geometry.toNonIndexed() : item.geometry.clone();
      copies.push(g);
      g.applyMatrix4(item.matrix);
      if (!g.hasAttribute('normal')) g.computeVertexNormals();
      const count = g.getAttribute('position').count;
      const source = g.getAttribute('color');
      const tint = new Color(item.color);
      const rgb: number[] = [];
      for (let i = 0; i < count; i++) {
        rgb.push(tint.r * (source?.getX(i) ?? 1), tint.g * (source?.getY(i) ?? 1),
          tint.b * (source?.getZ(i) ?? 1));
      }
      for (const name of Object.keys(g.attributes)) {
        if (name !== 'position' && name !== 'normal') g.deleteAttribute(name);
      }
      g.setAttribute('color', new Float32BufferAttribute(rgb, 3));
    }
    const merged = mergeGeometries(copies, false);
    if (!merged) throw new Error('Incompatible prop geometry');
    return merged;
  } finally {
    for (const g of copies) g.dispose();
  }
}

export function instances(
  group: Group, geometry: BufferGeometry, material: Material, parts: readonly Part[], name: string,
): InstancedMesh {
  const mesh = new InstancedMesh(geometry, material, parts.length);
  mesh.name = name;
  const tint = new Color();
  parts.forEach((p, i) => {
    mesh.setMatrixAt(i, p.matrix);
    mesh.setColorAt(i, tint.set(p.color));
  });
  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  mesh.receiveShadow = true;
  mesh.computeBoundingSphere();
  group.add(mesh);
  return mesh;
}

export function release(group: Group): void {
  const geometries = new Set<BufferGeometry>();
  const materials = new Set<Material>();
  group.traverse(obj => {
    if (!(obj instanceof Mesh)) return;
    geometries.add(obj.geometry);
    const list: Material[] = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const m of list) materials.add(m);
    if (obj instanceof InstancedMesh) obj.dispose();
  });
  group.removeFromParent();
  group.clear();
  geometries.forEach(g => g.dispose());
  materials.forEach(m => m.dispose());
}

export function triangles(vertices: number[]): BufferGeometry {
  const g = new BufferGeometry();
  g.setAttribute('position', new Float32BufferAttribute(vertices, 3));
  g.computeVertexNormals();
  return g;
}

/** A split slab with a broad level crown and chipped shoulders. Unit height and
 * nominal unit diameter. Adjacent courses can share the same bearing plane. */
export function slab(seed: number, sides = 9): BufferGeometry {
  const rand = seededRandom(seed);
  const loops: Triple[][] = [[], [], [], []];
  for (let i = 0; i < sides; i++) {
    const a = (i + 0.3 * rand()) * Math.PI * 2 / sides;
    const x = Math.cos(a) * (0.45 + rand() * 0.05);
    const z = Math.sin(a) * (0.45 + rand() * 0.05);
    loops[0]!.push([x * 0.8, -0.5, z * 0.82]);
    loops[1]!.push([x, -0.33 + rand() * 0.12, z]);
    loops[2]!.push([x * 0.98, 0.18 + rand() * 0.19, z * 0.98]);
    loops[3]!.push([x * (0.77 + rand() * 0.12), 0.5, z * 0.84]);
  }
  const v: number[] = [];
  for (let i = 0; i < sides; i++) {
    const j = (i + 1) % sides;
    for (let k = 0; k < 3; k++) {
      const a = loops[k]!, b = loops[k + 1]!;
      v.push(...a[i]!, ...b[i]!, ...a[j]!, ...a[j]!, ...b[i]!, ...b[j]!);
    }
    v.push(0, 0.5, 0, ...loops[3]![j]!, ...loops[3]![i]!);
    v.push(0, -0.5, 0, ...loops[0]![i]!, ...loops[0]![j]!);
  }
  return triangles(v);
}

const surfaceNoise = `
varying vec3 propWorldPoint;
varying vec3 propLocalPoint;
float propHash(vec3 p) {
  p = fract(p * vec3(.1031,.11369,.13787));
  p += dot(p,p.yzx + 19.19);
  return fract((p.x + p.y) * p.z);
}
float propNoise(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  f = f*f*(3.0-2.0*f);
  vec3 e = vec3(1.,0.,0.);
  return mix(mix(mix(propHash(i),propHash(i+e.xyy),f.x),
                 mix(propHash(i+e.yxy),propHash(i+e.xxy),f.x),f.y),
             mix(mix(propHash(i+e.yyx),propHash(i+e.xyx),f.x),
                 mix(propHash(i+e.yxx),propHash(i+1.),f.x),f.y),f.z);
}
`;

export function surface(kind: 'wood' | 'stone', vertexColors = false): MeshStandardMaterial {
  const m = new MeshStandardMaterial({ roughness: kind === 'wood' ? 0.77 : 0.91, vertexColors });
  m.customProgramCacheKey = () => `prop-surface-3-${kind}`;
  m.onBeforeCompile = shader => {
    shader.vertexShader = shader.vertexShader.replace('#include <common>',
      '#include <common>\nvarying vec3 propWorldPoint;\nvarying vec3 propLocalPoint;')
      .replace('#include <project_vertex>', `
        propLocalPoint = position;
        vec4 propPlaced = vec4(transformed,1.);
        #ifdef USE_INSTANCING
          propPlaced = instanceMatrix * propPlaced;
        #endif
        propWorldPoint = (modelMatrix * propPlaced).xyz;
        #include <project_vertex>`);
    const grain = kind === 'wood' ? `
      vec3 axis = vec3(0.,1.,0.);
      #ifdef USE_INSTANCING
        float propUnused = 0.;
      #endif
      float longGrain = propNoise(propWorldPoint * vec3(29.,3.,23.));
      float crossGrain = propNoise(propWorldPoint * vec3(3.,29.,23.));
      float figure = mix(longGrain,crossGrain,step(2.75,propLocalPoint.y));
      float threadWidth = fwidth(figure)*43.;
      float tone = .84 + .24*figure + .045*cos(43.*figure)*(1.-smoothstep(.3,2.,threadWidth));
    ` : `
      float figure = propNoise(propWorldPoint*13.)*.72 + propNoise(propWorldPoint*47.)*.28;
      float tone = .79 + .36*figure;
    `;
    shader.fragmentShader = shader.fragmentShader.replace('#include <common>',
      `#include <common>\n${surfaceNoise}`)
      .replace('#include <color_fragment>', `#include <color_fragment>
        ${grain}
        vec3 propFace = normalize(cross(dFdx(propWorldPoint),dFdy(propWorldPoint)) + vec3(1.e-14));
        float propWear = smoothstep(.1,.75,abs(propFace.y))*(1.-smoothstep(.82,1.,abs(propFace.y)));
        float propDust = smoothstep(.36,.9,propFace.y)*(1.-smoothstep(.23,.57,figure));
        diffuseColor.rgb *= tone + .14*propWear;
        diffuseColor.rgb = mix(diffuseColor.rgb,vec3(.28,.225,.166),.075*propDust);`)
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
        roughnessFactor = clamp(roughnessFactor + .12*(figure-.5) + .06*propDust - .08*propWear,.42,1.);`);
  };
  return m;
}
