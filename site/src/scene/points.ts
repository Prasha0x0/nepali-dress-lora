// The cloud of thread points. Its path from noise to the dress is computed before the build with the exact
// denoiser of the point cloud (scripts/diffuse_points.py). Each point carries 8 saved states: position and colour.
import { BufferAttribute, BufferGeometry, InterleavedBuffer, InterleavedBufferAttribute, NormalBlending, Points, ShaderMaterial, Vector3 } from 'three';

export const STATES = 8;
const HEADER = 32;

const vert = /* glsl */ `
attribute vec4 s0, s1, s2, s3, s4, s5, s6, s7;
attribute float aSeed;
uniform float uT, uTime, uSize, uScale, uSpread, uWind, uShow, uStitch, uFill;
uniform vec3 uMin, uRange;
varying vec3 vCol;
varying float vA, vAng, vLong, vSew;
vec3 col565(float v) {
  float n = floor(v * 65535.0 + 0.5);
  float r = floor(n / 2048.0), g = floor(mod(n, 2048.0) / 32.0), b = mod(n, 32.0);
  return vec3(r / 31.0, g / 63.0, b / 31.0);
}
vec4 st(int i) {
  if (i <= 0) return s0; if (i == 1) return s1; if (i == 2) return s2; if (i == 3) return s3;
  if (i == 4) return s4; if (i == 5) return s5; if (i == 6) return s6; return s7;
}
void main() {
  // The hem comes first and the cloth grows upward from it.
  float own = clamp(uT * mix(1.32, 1.0, smoothstep(0.0, 0.55, s7.y)), 0.0, 1.0);
  float x = own * 7.0;
  int i = int(min(floor(x), 6.0));
  float f = x - float(i);
  vec4 a = st(i), b = st(i + 1);
  vec3 p = uMin + mix(a.xyz, b.xyz, f) * uRange;
  vCol = mix(col565(a.w), col565(b.w), f);
  float loose = 1.0 - smoothstep(0.35, 0.95, own);
  // Before the first step the points only drift, like snow and loose thread.
  float s = aSeed * 6.2831;
  vec3 drift = vec3(sin(uTime * 0.21 + s * 7.0) + sin(uTime * 0.13 + s * 3.0), sin(uTime * 0.17 + s * 5.0), cos(uTime * 0.19 + s * 9.0));
  p += drift * 0.11 * loose;
  p.xz *= 1.0 + uSpread * loose;
  p.y += (p.y - 0.9) * uSpread * 0.45 * loose;
  p.x += uWind * loose * 0.2;
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  gl_Position = projectionMatrix * mv;
  float sz = uSize * mix(1.0, 2.6 + 2.4 * fract(aSeed * 91.7), loose);
  // A dress of stitches: large enough that the stitches close the cloth.
  sz *= mix(1.0, uFill, uStitch * (1.0 - loose));
  gl_PointSize = clamp(sz * uScale / -mv.z, 1.0, 22.0 + 26.0 * uStitch);
  vAng = s * 4.0 + uTime * 0.25 * loose * (fract(aSeed * 13.0) - 0.5);
  vLong = loose;
  vSew = uStitch * (1.0 - loose);
  if (vSew > 0.5) vAng = (fract(aSeed * 57.0) < 0.5 ? 0.62 : -0.62) + 0.3 * (fract(aSeed * 23.0) - 0.5);
  // Threads far from the figure stay thin and quiet.
  float away = smoothstep(0.35, 1.5, length(p.xz)) * loose;
  gl_PointSize = max(1.0, gl_PointSize * (1.0 - 0.45 * away));
  vA = uShow * smoothstep(0.2, 1.2, -mv.z) * (1.0 - 0.6 * away);
}`;

const frag = /* glsl */ `
varying vec3 vCol;
varying float vA, vAng, vLong, vSew;
uniform float uLift;
void main() {
  vec2 q = gl_PointCoord - 0.5;
  float c = cos(vAng), s = sin(vAng);
  q = vec2(c * q.x - s * q.y, s * q.x + c * q.y);
  q.y += vLong * 0.35 * q.x * q.x;
  // A short thread while it is loose, a round stitch when it arrives.
  float half_ = max(0.36 * vLong, 0.24 * vSew);
  float r = mix(mix(0.46, 0.21, vSew), 0.085, vLong);
  float d = length(vec2(max(abs(q.x) - half_, 0.0), q.y)) - r;
  float a = 1.0 - smoothstep(-0.05, 0.03, d);
  if (a < 0.02) discard;
  if (vSew > 0.5 && a < 0.5) discard;
  // The crown of a stitch catches the light, its edge is dark.
  float crown = mix(1.0, 0.72 + 0.5 * smoothstep(0.0, -r, d) + 0.16 * q.y / r, vSew);
  gl_FragColor = vec4(vCol * crown * (1.0 + uLift * vLong) + uLift * 0.12 * vLong + 0.02 * vSew, a * vA);
}`;

export class ThreadCloud {
  readonly object: Points;
  readonly count: number;
  private readonly material: ShaderMaterial;
  private readonly geometry = new BufferGeometry();

  /** File: 32 byte header (count, states, min xyz, range xyz), then for each point 8 x (uint16 x, y, z, rgb565). */
  constructor(data: ArrayBuffer, limit: number) {
    const head = new DataView(data, 0, HEADER);
    const total = head.getUint32(0, true);
    if (head.getUint32(4, true) !== STATES) throw new Error('Unexpected number of saved states');
    const f = (o: number) => head.getFloat32(o, true);
    const min = new Vector3(f(8), f(12), f(16));
    const range = new Vector3(f(20), f(24), f(28));
    this.count = Math.min(total, limit);
    const raw = new Uint16Array(data, HEADER, this.count * STATES * 4);
    const buf = new InterleavedBuffer(raw, STATES * 4);
    for (let i = 0; i < STATES; i++) this.geometry.setAttribute(`s${i}`, new InterleavedBufferAttribute(buf, 4, i * 4, true));
    const seed = new Float32Array(this.count);
    for (let i = 0; i < this.count; i++) seed[i] = (i * 0.61803398875) % 1;
    this.geometry.setAttribute('aSeed', new BufferAttribute(seed, 1));
    this.geometry.setAttribute('position', new BufferAttribute(new Float32Array(this.count * 3), 3));
    this.material = new ShaderMaterial({
      vertexShader: vert, fragmentShader: frag, transparent: true, depthWrite: false, blending: NormalBlending, toneMapped: false,
      uniforms: {
        uT: { value: 0 }, uTime: { value: 0 }, uSize: { value: 0.0105 }, uScale: { value: 800 }, uSpread: { value: 0.9 }, uWind: { value: 0 },
        uShow: { value: 0 }, uMin: { value: min }, uRange: { value: range }, uLift: { value: 0.4 }, uStitch: { value: 0 }, uFill: { value: 1 },
      },
    });
    this.object = new Points(this.geometry, this.material);
    this.object.frustumCulled = false;
    this.object.renderOrder = 5;
  }

  /** Draw fewer points. The first points of the file are a fair sample of all. */
  limit(points: number): void { this.geometry.setDrawRange(0, Math.min(points, this.count)); }

  /** stitch: 1 makes a dress of stitches from the points that have arrived. */
  set(t: number, show: number, time: number, scale: number, spread: number, wind: number, stitch = 0): void {
    const u = this.material.uniforms;
    u.uT!.value = t;
    u.uShow!.value = show;
    u.uTime!.value = time;
    u.uScale!.value = scale;
    u.uSpread!.value = spread;
    u.uWind!.value = wind;
    u.uStitch!.value = stitch;
    u.uFill!.value = 1.95 * Math.sqrt(20000 / Math.min(this.count, this.geometry.drawRange.count));
    this.material.depthWrite = stitch > 0.5 && t > 0.8;
    this.object.visible = show > 0.004;
  }

  dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
  }
}
