// A dress model: parts, thread-by-thread appearance, highlight, isolation, layers pulled apart.
import { Box3, Color, DoubleSide, Group, Mesh, MeshStandardMaterial, Raycaster, ShaderMaterial, Texture, Vector3, type Camera, type Material, type Object3D, type Vector2 } from 'three';
import type { Model, Part } from './types';

interface Slot {
  part: Part;
  node: Object3D;
  base: Vector3;
  ghost: { value: number };
  lit: { value: number };
  meshes: Mesh[];
}

const DISSOLVE_HEAD = /* glsl */ `
uniform float uReveal, uGhost, uLit;
uniform vec3 uLitColor;
varying vec3 vDressPos;
float dHash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float dNoise(vec3 x) {
  vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(dHash(i), dHash(i + vec3(1,0,0)), f.x), mix(dHash(i + vec3(0,1,0)), dHash(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(dHash(i + vec3(0,0,1)), dHash(i + vec3(1,0,1)), f.x), mix(dHash(i + vec3(0,1,1)), dHash(i + vec3(1,1,1)), f.x), f.y), f.z);
}`;

/** Writes only the depth, a little behind the cloth. Then the light is computed only for the threads that show, not for
 *  the blouse under the shawl and the figure under the blouse. This halves the work for a near view. */
const DEPTH = new ShaderMaterial({
  vertexShader: 'void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }', fragmentShader: 'void main() { gl_FragColor = vec4(0.0); }',
  colorWrite: false, side: DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
});

export class Dress {
  readonly object = new Group();
  readonly turntable = new Group();
  readonly slots: Slot[] = [];
  readonly height: number;
  private readonly reveal = { value: 0 };
  private readonly litColor = { value: new Color('#ffd9a0') };
  /** The model is new: the graphics card has not seen it yet. */
  warm = false;
  private selected: string | null = null;
  private isolated = false;
  private spread = 0;
  private spreadTarget = 0;
  private readonly shells: { shell: Mesh; slot: Slot }[] = [];
  private readonly ray = new Raycaster();
  private readonly tmp = new Vector3();

  constructor(readonly model: Model, gltf: Group, shadows: boolean) {
    this.turntable.add(gltf);
    this.object.add(this.turntable);
    this.height = model.height;
    gltf.updateMatrixWorld(true);
    const seen = new Set<Material>();
    for (const part of model.parts) {
      const node = gltf.getObjectByName(part.node) ?? gltf.getObjectByName(part.node.replaceAll('.', ''));
      if (!node) continue;
      const slot: Slot = { part, node, base: node.position.clone(), ghost: { value: 0 }, lit: { value: 0 }, meshes: [] };
      node.traverse((o) => {
        if (!(o instanceof Mesh)) return;
        o.castShadow = o.receiveShadow = shadows;
        slot.meshes.push(o);
        const list = (Array.isArray(o.material) ? o.material : [o.material]) as Material[];
        const own = list.map((m) => {
          const k = seen.has(m) ? m.clone() : m;
          seen.add(k);
          this.patch(k, slot);
          return k;
        });
        o.material = Array.isArray(o.material) ? own : own[0]!;
      });
      for (const m of slot.meshes) {
        const shell = new Mesh(m.geometry, DEPTH);
        shell.renderOrder = -1;
        shell.raycast = () => {};
        m.add(shell);
        this.shells.push({ shell, slot });
      }
      this.slots.push(slot);
    }
  }

  private patch(m: Material, slot: Slot): void {
    if (!(m instanceof MeshStandardMaterial)) return;
    m.onBeforeCompile = (s) => {
      s.uniforms.uReveal = this.reveal;
      s.uniforms.uGhost = slot.ghost;
      s.uniforms.uLit = slot.lit;
      s.uniforms.uLitColor = this.litColor;
      s.vertexShader = s.vertexShader
        .replace('#include <common>', '#include <common>\nvarying vec3 vDressPos;')
        .replace('#include <begin_vertex>', '#include <begin_vertex>\nvDressPos = (modelMatrix * vec4(position, 1.0)).xyz;');
      s.fragmentShader = s.fragmentShader
        .replace('#include <common>', `#include <common>\n${DISSOLVE_HEAD}`)
        .replace('#include <clipping_planes_fragment>', `#include <clipping_planes_fragment>
          // A finished dress needs no noise.
          float dn = 0.0;
          if (uReveal < 0.999) {
            dn = dNoise(vDressPos * 46.0) * 0.55 + dNoise(vDressPos * vec3(210.0, 34.0, 210.0)) * 0.45;
            if (dn > uReveal * 1.08) discard;
          }
          if (uGhost > 0.01) {
            vec2 c = mod(gl_FragCoord.xy, 4.0);
            float b = fract(dot(floor(c), vec2(0.5, 0.3125)) + floor(c.y) * 0.1875);
            if (b < uGhost * 0.94) discard;
          }`)
        .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
          float edge = 1.0 - smoothstep(0.0, 0.1, uReveal * 1.08 - dn);
          totalEmissiveRadiance += diffuseColor.rgb * edge * step(uReveal, 0.99) * 0.9;
          float rimLit = pow(1.0 - saturate(dot(normalize(vNormal), normalize(vViewPosition))), 2.5);
          totalEmissiveRadiance += uLitColor * uLit * (diffuseColor.rgb * 0.22 + rimLit * 0.16);`);
    };
    m.customProgramCacheKey = () => 'dress';
    m.needsUpdate = true;
  }

  setReveal(v: number): void {
    this.reveal.value = v;
    this.object.visible = v > 0.003;
    // Cloth with holes has no use for it.
    for (const { shell, slot } of this.shells) shell.visible = v > 0.999 && slot.ghost.value < 0.01;
  }

  /** All pictures of the materials. */
  maps(): Set<Texture> {
    const all = new Set<Texture>();
    for (const s of this.slots) for (const m of s.meshes) for (const k of [m.material].flat() as Material[]) for (const t of Object.values(k)) if (t instanceof Texture) all.add(t);
    return all;
  }

  /** Shadows on or off, until the next update. */
  shade(on: boolean): void { for (const s of this.slots) for (const m of s.meshes) m.castShadow = on; }

  select(id: string | null): void { this.selected = id; }
  isolate(on: boolean): void { this.isolated = on; }
  pull(v: number): void { this.spreadTarget = v; }

  /** Takes over what the visitor chose on another model of the same dress. */
  adopt(from: Dress): void {
    this.selected = from.selected;
    this.isolated = from.isolated;
    this.spread = from.spread;
    this.spreadTarget = from.spreadTarget;
  }

  /** Returns true while something still moves. */
  update(dt: number, still: boolean): boolean {
    const k = still ? 1 : 1 - Math.exp(-dt * 8);
    let busy = false;
    this.spread += (this.spreadTarget - this.spread) * k;
    if (Math.abs(this.spreadTarget - this.spread) > 0.001) busy = true;
    for (const s of this.slots) {
      const on = s.part.id === this.selected;
      const ghost = this.isolated && this.selected && !on ? 1 : 0;
      const lit = on ? 1 : 0;
      s.ghost.value += (ghost - s.ghost.value) * k;
      s.lit.value += (lit - s.lit.value) * k;
      if (Math.abs(ghost - s.ghost.value) + Math.abs(lit - s.lit.value) > 0.004) busy = true;
      const [x, y, z] = s.part.explode;
      s.node.position.set(s.base.x + x * this.spread, s.base.y + y * this.spread, s.base.z + z * this.spread);
      const hidden = s.ghost.value > 0.5;
      for (const m of s.meshes) m.castShadow = m.receiveShadow && !hidden;
    }
    return busy;
  }

  /** World position of the hotspot, and whether it faces the camera. */
  hotspot(slot: Slot, camera: Camera, out: Vector3): boolean {
    const [hx, hy, hz] = slot.part.hotspot;
    const [ex, ey, ez] = slot.part.explode;
    out.set(hx + ex * this.spread, hy + ey * this.spread, hz + ez * this.spread);
    const n = this.tmp.set(hx, 0, hz);
    if (n.lengthSq() < 1e-6) n.set(0, 0, 1);
    n.normalize().transformDirection(this.turntable.matrixWorld);
    this.turntable.localToWorld(out);
    const to = new Vector3().subVectors(camera.position, out).normalize();
    return n.dot(to) > -0.05;
  }

  pick(at: Vector2, camera: Camera): string | null {
    this.ray.setFromCamera(at, camera);
    const hits = this.ray.intersectObjects(this.slots.filter((s) => s.ghost.value < 0.5).map((s) => s.node), true);
    const first = hits[0]?.object;
    if (!first) return null;
    for (const s of this.slots) if (s.meshes.includes(first as Mesh)) return s.part.id;
    return null;
  }

  bounds(): Box3 { return new Box3().setFromObject(this.turntable); }

  dispose(): void {
    this.turntable.traverse((o) => {
      if (!(o instanceof Mesh)) return;
      o.geometry.dispose();
      for (const m of [o.material].flat() as Material[]) {
        for (const t of Object.values(m)) if (t instanceof Texture) { t.dispose(); (t.image as Partial<ImageBitmap> | null)?.close?.(); }
        m.dispose();
      }
    });
  }
}
