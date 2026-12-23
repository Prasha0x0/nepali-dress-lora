// A painted plate with a depth map. Every pixel sits at its own distance along its own ray, so the painting
// is exact from the painter's place, and it opens into real parallax when the camera moves.
import {
  BufferAttribute, BufferGeometry, Color, Mesh, PerspectiveCamera, Scene, ShaderMaterial, SRGBColorSpace, Texture, Vector2, WebGLRenderTarget,
  type WebGLRenderer,
} from 'three';
import type { Place } from './places';
import type { Detail } from './types';

const FOV = 46;
const TAN = Math.tan((FOV * Math.PI) / 360);

const vert = /* glsl */ `
uniform sampler2D uDepth;
uniform float uTan, uAspect;
varying vec2 vUv;
varying float vD;
void main() {
  vUv = uv;
  float d = texture2D(uDepth, uv).r;
  vD = d;
  float dist = 1.0 / mix(1.0 / 70.0, 1.0 / 4.2, d);
  vec3 p = vec3((uv.x - 0.5) * 2.0 * uTan * uAspect, (uv.y - 0.5) * 2.0 * uTan, -1.0) * dist;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
}`;

const NOISE = /* glsl */ `
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
`;

const frag = /* glsl */ `
uniform sampler2D uMap;
uniform float uTime, uMix, uMist, uLamps, uVeil, uGrain, uDim, uBlur;
uniform vec3 uMistColor, uVeilColor;
varying vec2 vUv;
varying float vD;
${NOISE}float fbm(vec2 p) { float a = 0.5, s = 0.0; for (int i = 0; i < 4; i++) { s += a * noise(p); p = p * 2.03 + 17.1; a *= 0.5; } return s; }
void main() {
  // For a near view of the cloth, the painting goes out of focus: four soft samples from its smaller copies.
  vec3 col;
  if (uBlur > 0.01) {
    vec2 e = uBlur * vec2(0.0032, 0.0048);
    float b = uBlur * 2.6;
    col = 0.25 * (texture2D(uMap, vUv + e, b).rgb + texture2D(uMap, vUv - e, b).rgb + texture2D(uMap, vUv + vec2(e.x, -e.y), b).rgb + texture2D(uMap, vUv + vec2(-e.x, e.y), b).rgb);
  } else col = texture2D(uMap, vUv).rgb;
  // Lamps breathe: only warm and bright paint reacts.
  float warm = smoothstep(0.16, 0.5, col.r - col.b) * smoothstep(0.5, 0.95, col.r);
  if (warm * uLamps > 0.002) {
    float fl = noise(vec2(uTime * 2.1, floor(vUv.x * 14.0) + floor(vUv.y * 9.0) * 7.0)) - 0.4;
    col += col * warm * fl * uLamps;
  }
  // Mist drifts in the middle distance.
  float band = smoothstep(0.02, 0.2, vD) * (1.0 - smoothstep(0.3, 0.62, vD));
  if (band > 0.004) {
    float m = fbm(vec2(vUv.x * 4.0 - uTime * 0.018, vUv.y * 9.0 + uTime * 0.006));
    col = mix(col, uMistColor, clamp(band * smoothstep(0.38, 0.82, m) * uMist * 1.7, 0.0, 0.85));
  }
  // Paper grain, fixed to the painting.
  float g = noise(vUv * vec2(1500.0, 860.0)) - 0.5;
  col += g * uGrain;
  col *= uDim;
  col = mix(col, uVeilColor, uVeil);
  float a = 1.0;
  if (uMix < 0.999) {
    // The next place comes through the mist: far things first, the near ground last.
    float n = fbm(vUv * vec2(3.2, 4.6) + vec2(uTime * 0.01, 3.7));
    float k = uMix * 1.75 - 0.32 - vD * 0.35;
    a = smoothstep(n - 0.13, n + 0.13, k);
    col = mix(col, uMistColor, (1.0 - abs(a * 2.0 - 1.0)) * 0.55);
  }
  gl_FragColor = vec4(col, a);
}`;

function grid(nx: number, ny: number): BufferGeometry {
  const g = new BufferGeometry();
  const uv = new Float32Array((nx + 1) * (ny + 1) * 2);
  const pos = new Float32Array((nx + 1) * (ny + 1) * 3);
  let k = 0;
  for (let y = 0; y <= ny; y++) for (let x = 0; x <= nx; x++) { uv[k++] = x / nx; uv[k++] = y / ny; }
  const idx = new Uint32Array(nx * ny * 6);
  k = 0;
  for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
    const a = y * (nx + 1) + x, b = a + 1, c = a + nx + 1, d = c + 1;
    idx.set([a, b, d, a, d, c], k); k += 6;
  }
  g.setAttribute('position', new BufferAttribute(pos, 3));
  g.setAttribute('uv', new BufferAttribute(uv, 2));
  g.setIndex(new BufferAttribute(idx, 1));
  return g;
}

export interface Plate { map: Texture; depth: Texture; aspect: number }

class Layer {
  readonly scene = new Scene();
  readonly material: ShaderMaterial;
  constructor(geometry: BufferGeometry, blank: Texture, transparent: boolean) {
    this.material = new ShaderMaterial({
      vertexShader: vert, fragmentShader: frag, transparent, toneMapped: false,
      uniforms: {
        uMap: { value: blank }, uDepth: { value: blank }, uTan: { value: TAN }, uAspect: { value: 16 / 9 }, uTime: { value: 0 },
        uMix: { value: 1 }, uMist: { value: 0 }, uLamps: { value: 0 }, uVeil: { value: 0 }, uGrain: { value: 0.035 }, uDim: { value: 1 }, uBlur: { value: 0 },
        uMistColor: { value: new Color() }, uVeilColor: { value: new Color() },
      },
    });
    const mesh = new Mesh(geometry, this.material);
    mesh.frustumCulled = false;
    this.scene.add(mesh);
  }
}

export class Backdrop {
  readonly camera = new PerspectiveCamera(FOV, 1, 0.1, 200);
  private readonly geometry: BufferGeometry;
  private readonly blank = new Texture();
  private readonly a: Layer;
  private readonly b: Layer;
  private readonly shift = new Vector2();
  /** For the film on a slow graphics card: the painting goes into a smaller picture without smooth edges first.
   *  The paper grain comes in full size after it, so the picture does not look soft. */
  private readonly small = new WebGLRenderTarget(2, 2, { generateMipmaps: false });
  private readonly flat = new Scene();
  private readonly sheet = new BufferGeometry();
  private readonly size = new Vector2();
  private readonly copy = new ShaderMaterial({
    depthTest: false, depthWrite: false, toneMapped: false,
    uniforms: { uFrom: { value: this.small.texture } },
    vertexShader: 'varying vec2 vUv; void main() { vUv = position.xy * 0.5 + 0.5; gl_Position = vec4(position.xy, 0.0, 1.0); }',
    fragmentShader: `uniform sampler2D uFrom; varying vec2 vUv;
      ${NOISE}
      void main() { gl_FragColor = vec4(texture2D(uFrom, vUv).rgb + (noise(vUv * vec2(1500.0, 860.0)) - 0.5) * 0.035, 1.0); }`,
  });

  constructor(detail: Detail) {
    const n = [72, 128, 192][detail]!;
    this.geometry = grid(n, Math.round((n * 9) / 16));
    this.a = new Layer(this.geometry, this.blank, false);
    this.b = new Layer(this.geometry, this.blank, true);
    this.sheet.setAttribute('position', new BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
    const mesh = new Mesh(this.sheet, this.copy);
    mesh.frustumCulled = false;
    this.flat.add(mesh);
  }

  /** Cover the viewport with the painting. dy moves the picture down in CSS pixels. */
  fit(w: number, h: number, dy: number, paint: number): void {
    const over = 1.1 + (2 * Math.abs(dy)) / h;
    const aspect = w / h;
    const halfH = Math.min(TAN, (TAN * paint) / aspect) / over;
    this.camera.fov = (Math.atan(halfH) * 360) / Math.PI;
    this.camera.aspect = aspect;
    this.shift.set(0, dy);
    this.camera.setViewOffset(w, h, 0, -dy, w, h);
    this.camera.updateProjectionMatrix();
  }

  private apply(layer: Layer, place: Place, plate: Plate, time: number, mix: number, veil: number, veilColor: Color, dim: number, blur: number): void {
    const u = layer.material.uniforms;
    u.uMap!.value = plate.map;
    u.uDepth!.value = plate.depth;
    u.uAspect!.value = plate.aspect;
    u.uTime!.value = time;
    u.uMix!.value = mix;
    u.uMist!.value = place.mistAmount;
    u.uLamps!.value = place.lamps;
    (u.uMistColor!.value as Color).copy(place.mist).convertLinearToSRGB();
    u.uVeil!.value = veil;
    (u.uVeilColor!.value as Color).copy(veilColor).convertLinearToSRGB();
    u.uDim!.value = dim;
    u.uBlur!.value = blur;
  }

  /** Prepares the shaders. The canvas and the smaller picture need their own ones. */
  prepare(r: WebGLRenderer): Promise<unknown>[] {
    const jobs: Promise<unknown>[] = [];
    for (const target of [null, this.small]) {
      r.setRenderTarget(target);
      jobs.push(r.compileAsync(this.a.scene, this.camera), r.compileAsync(this.b.scene, this.camera));
    }
    r.setRenderTarget(null);
    jobs.push(r.compileAsync(this.flat, this.camera));
    return jobs;
  }

  /** Like render, with fewer pixels: scale is the part of the full width. */
  renderSmall(r: WebGLRenderer, scale: number, time: number, from: [Place, Plate], to: [Place, Plate] | null, mix: number, veilColor: Color, dim: number, blur: number): void {
    r.getDrawingBufferSize(this.size);
    const w = Math.max(2, Math.round(this.size.x * scale)), h = Math.max(2, Math.round(this.size.y * scale));
    if (this.small.width !== w || this.small.height !== h) this.small.setSize(w, h);
    const a = this.a.material.uniforms.uGrain!, b = this.b.material.uniforms.uGrain!, scissor = r.getScissorTest();
    a.value = b.value = 0;
    r.setScissorTest(false);
    r.setRenderTarget(this.small);
    r.clearDepth();
    this.render(r, time, from, to, mix, 0, veilColor, dim, blur);
    r.setRenderTarget(null);
    r.setScissorTest(scissor);
    a.value = b.value = 0.035;
    r.render(this.flat, this.camera);
  }

  render(r: WebGLRenderer, time: number, from: [Place, Plate], to: [Place, Plate] | null, mix: number, veil: number, veilColor: Color, dim: number, blur = 0): void {
    this.apply(this.a, from[0], from[1], time, 1, veil, veilColor, dim, blur);
    r.render(this.a.scene, this.camera);
    r.clearDepth();
    if (to && mix > 0) {
      this.apply(this.b, to[0], to[1], time, mix, veil, veilColor, dim, blur);
      r.render(this.b.scene, this.camera);
      r.clearDepth();
    }
  }

  dispose(): void {
    this.geometry.dispose();
    this.a.material.dispose();
    this.b.material.dispose();
    this.blank.dispose();
    this.small.dispose();
    this.sheet.dispose();
    this.copy.dispose();
  }
}

/** Gives a picture back: from the graphics card, and its decoded copy. */
export function release(t: Texture): void {
  t.dispose();
  (t.image as Partial<ImageBitmap> | null)?.close?.();
}

/** Loads a group of pictures. If one of them fails, or if the use of them fails, all of them are given back. */
export async function acquire<T>(urls: readonly string[], get: (url: string) => Promise<Texture>, use: (all: Texture[]) => Promise<T>): Promise<T> {
  const got = await Promise.allSettled(urls.map(get)), all = got.flatMap((g) => (g.status === 'fulfilled' ? [g.value] : []));
  try {
    const lost = got.find((g) => g.status === 'rejected');
    if (lost) throw lost.reason;
    return await use(all);
  } catch (e) {
    all.forEach(release);
    throw e;
  }
}

export function preparePlate(map: Texture, depth: Texture, anisotropy: number): Plate {
  // The shader writes display values, so the painting stays in sRGB without a conversion.
  map.colorSpace = '' as typeof SRGBColorSpace;
  map.anisotropy = anisotropy;
  depth.generateMipmaps = false;
  const size = map.image as { width: number; height: number };
  return { map, depth, aspect: size.width / size.height };
}
