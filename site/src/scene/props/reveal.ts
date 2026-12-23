// Lets the things of a place appear from the middle outward, with a loose edge like the cloth of the dresses.
import { Mesh, MeshStandardMaterial, type Material, type Object3D } from 'three';

/** Returns the amount as a uniform: 0 hides the group, 1 shows all of it. */
export function revealable(group: Object3D): { value: number } {
  const amount = { value: 1 }, done = new Set<Material>();
  group.traverse((o) => {
    if (!(o instanceof Mesh)) return;
    for (const m of [o.material].flat() as Material[]) {
      if (done.has(m) || !(m instanceof MeshStandardMaterial)) continue;
      done.add(m);
      const before = m.onBeforeCompile.bind(m), key = m.customProgramCacheKey.bind(m)();
      m.onBeforeCompile = (s, r) => {
        before(s, r);
        s.uniforms.uAppear = amount;
        s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vAppear;')
          .replace('#include <project_vertex>', `
            vec4 appearAt = vec4(transformed, 1.0);
            #ifdef USE_INSTANCING
              appearAt = instanceMatrix * appearAt;
            #endif
            vAppear = (modelMatrix * appearAt).xyz;
            #include <project_vertex>`);
        s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>
          varying vec3 vAppear;
          uniform float uAppear;
          float appearHash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }`)
          .replace('#include <clipping_planes_fragment>', `#include <clipping_planes_fragment>
          if (uAppear < 0.999 && appearHash(floor(vAppear * 70.0)) * 0.14 + min(length(vAppear.xz) / 1.4, 1.0) * 0.82 > uAppear) discard;`);
      };
      m.customProgramCacheKey = () => `${key}-appear`;
    }
  });
  return amount;
}
