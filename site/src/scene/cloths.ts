// Three hanging cloths with real saved steps of the image model. From one step to the next, each thread of the cloth
// changes at its own moment. No picture is blended with another one: a thread shows the old step or the new step.
import { Color, CylinderGeometry, DoubleSide, Group, Mesh, MeshStandardMaterial, PlaneGeometry, ShaderMaterial, Texture } from 'three';
import { acquire, release } from './backdrop';
import type { Detail } from './types';

const WIDTH = 1, HEIGHT = 1.5, FRINGE = 0.06, TOP = 1.68;

const vert = /* glsl */ `
uniform float uTime, uSeed;
varying vec2 vUv;
varying float vShade;
void main() {
  vUv = uv;
  float down = 1.0 - uv.y;
  vec3 p = position;
  float a = uv.x * 5.0 + uSeed * 4.0 + uTime * 0.7, b = uv.x * 11.0 - uTime * 0.5 + uv.y * 3.0;
  p.z += (0.012 + 0.03 * down) * sin(a) + 0.006 * sin(b);
  p.z += 0.05 * down * sin(uTime * 0.55 + uSeed * 7.0);
  p.x += 0.012 * down * sin(uTime * 0.43 + uSeed * 5.0);
  vShade = 1.0 - 0.07 * cos(a) * (0.4 + down) - 0.02 * cos(b);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
}`;
const frag = /* glsl */ `
uniform sampler2D uA, uB;
uniform float uK, uFray, uLight, uFresh, uSeed;
uniform vec3 uHem, uEdge;
varying vec2 vUv;
varying float vShade;
const float FRINGE = ${(FRINGE / (HEIGHT + FRINGE)).toFixed(5)}, ROWS = 170.0, ENDS = 110.0, HEM = 0.026;
float hash(float n) { float p = fract(n * 0.1031); p *= p + 33.33; return fract(p * (p + p)); }
void main() {
  float y = (vUv.y - FRINGE) / (1.0 - FRINGE);
  float row = floor(y * ROWS), end = floor(vUv.x * ENDS);
  float fy = fract(y * ROWS), fx = fract(vUv.x * ENDS);
  float pixel = fwidth(y * ROWS);
  vec2 at = vec2((vUv.x - HEM) / (1.0 - 2.0 * HEM), (y - HEM * 0.66) / (1.0 - HEM * 1.33));
  vec3 one = texture2D(uA, at).rgb, two = texture2D(uB, at).rgb, col;
  if (y < 0.0) {
    // The fringe: loose warp ends below the hem.
    float len = 0.55 + 0.45 * hash(end + 7.0);
    if (-y * (1.0 - FRINGE) / FRINGE > len || abs(fx - 0.5) > 0.3 || mod(end, 3.0) > 1.0) discard;
    col = mix(uHem, uEdge, step(0.5, hash(end * 3.0)));
  } else if (at.x < 0.0 || at.x > 1.0 || at.y < 0.0 || at.y > 1.0) {
    col = mix(uHem, uEdge, step(0.72, fract((vUv.x + y * 1.5) * 26.0))) * (0.92 + 0.12 * fy);
  } else {
    // The shuttle: every weft thread runs from one side to the other, at its own moment.
    float own = hash(row + uSeed * 371.0);
    float run = (uK * 1.62 - own * 0.62) * 1.04;
    float x = mod(row, 2.0) < 1.0 ? at.x : 1.0 - at.x;
    col = x < run ? two : one;
    float tip = (1.0 - smoothstep(0.0, 0.05, abs(x - run))) * step(0.001, uK) * step(uK, 0.999);
    col += (vec3(1.0, 0.86, 0.6) - col) * tip * 0.5;
    // The relief of the cloth. It gets quiet when the picture is finished, and when it is too fine for the screen.
    float relief = (1.0 - smoothstep(0.35, 0.9, pixel)) * mix(0.16, 0.05, uFresh);
    col *= 1.0 - relief * (mod(row + end, 2.0) < 0.5 ? abs(fy - 0.5) : abs(fx - 0.5)) * 1.6;
  }
  if (uFray > 0.0) {
    // The cloth comes apart from the lower edge: weft threads slip out one after the other.
    float own = hash(row + 91.0) * 0.5 + max(0.0, vUv.y) * 0.42;
    float go = smoothstep(own, own + 0.16, uFray * 1.12);
    float x = hash(row + 17.0) < 0.5 ? vUv.x : 1.0 - vUv.x;
    if (go > 0.0 && (x < go * 1.01 || abs(fy - 0.5) > 0.5 - 0.28 * go)) discard;
  }
  gl_FragColor = vec4(col * vShade * uLight, 1.0);
}`;

export class Cloths {
  readonly group = new Group();
  private readonly sheet: PlaneGeometry;
  private readonly items: { mesh: Mesh; material: ShaderMaterial; steps: Texture[] }[] = [];
  private readonly rod = new CylinderGeometry(0.021, 0.021, 1, 14);
  private readonly wood = new MeshStandardMaterial({ color: '#5b3a24', roughness: 0.7 });
  private readonly beam = new Mesh(this.rod, this.wood);
  private readonly blank = new Texture();
  ready = false;

  constructor(detail: Detail, hems: readonly (readonly [Color, Color])[]) {
    const h = HEIGHT + FRINGE;
    this.sheet = new PlaneGeometry(WIDTH, h, 10 + detail * 8, 12 + detail * 8);
    this.sheet.translate(0, -h / 2, 0);
    hems.forEach(([hem, edge], i) => {
      const material = new ShaderMaterial({
        vertexShader: vert, fragmentShader: frag, side: DoubleSide, toneMapped: false,
        uniforms: {
          uA: { value: this.blank }, uB: { value: this.blank }, uK: { value: 0 }, uFray: { value: 0 }, uTime: { value: 0 }, uLight: { value: 1 },
          uFresh: { value: 0 }, uSeed: { value: i * 0.37 + 0.13 },
          uHem: { value: hem.clone().convertLinearToSRGB() }, uEdge: { value: edge.clone().convertLinearToSRGB() },
        },
      });
      const mesh = new Mesh(this.sheet, material);
      mesh.frustumCulled = false;
      this.items.push({ mesh, material, steps: [] });
      this.group.add(mesh);
    });
    this.beam.rotation.z = Math.PI / 2;
    this.beam.scale.set(1, 14, 1);
    this.group.add(this.beam);
    this.group.visible = false;
  }

  /** One list of pictures for each cloth, in the order of the steps. */
  async load(files: readonly (readonly string[])[], get: (url: string) => Promise<Texture>, use: (t: Texture) => Promise<void>): Promise<void> {
    await acquire(files.flat(), get, async (all) => {
      // The shader writes display values, so the pictures stay in sRGB without a conversion.
      for (const t of all) { t.colorSpace = '' as typeof t.colorSpace; t.anisotropy = 4; await use(t); }
      let at = 0;
      files.forEach((run, i) => { this.items[i]!.steps = all.slice(at, at += run.length); });
    });
    this.ready = true;
  }

  set(show: number, steps: readonly number[], fray: number, gap: number, time: number, light: number): void {
    this.group.visible = show > 0 && this.ready;
    if (!this.group.visible) return;
    this.beam.position.set(0, TOP + 0.012 + fray * fray * (3 - 2 * fray) * 1.7, 0);
    for (let i = 0; i < this.items.length; i++) {
      const { mesh, material, steps: all } = this.items[i]!, u = material.uniforms;
      const last = all.length - 1, at = Math.min(last, Math.max(0, steps[i]!)), from = Math.min(last - 1, Math.floor(at));
      u.uA!.value = all[from]!; u.uB!.value = all[from + 1]!; u.uK!.value = at - from;
      u.uFresh!.value = Math.max(0, at - last + 1);
      u.uFray!.value = fray; u.uTime!.value = time; u.uLight!.value = light;
      mesh.position.set((i - 1) * gap, TOP, 0);
      mesh.visible = fray < 0.995;
    }
  }

  dispose(): void {
    this.sheet.dispose(); this.rod.dispose(); this.wood.dispose(); this.blank.dispose();
    for (const { material, steps } of this.items) { material.dispose(); steps.forEach(release); }
  }
}
