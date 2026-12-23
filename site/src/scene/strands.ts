// Long loose threads. They drift through the whole picture, some of them close to the camera and out of focus.
// Then they wind around the figure and go into the cloth. All movement is in the vertex shader.
import { BufferAttribute, Color, DoubleSide, InstancedBufferAttribute, InstancedBufferGeometry, Mesh, ShaderMaterial, Vector2 } from 'three';

const vert = /* glsl */ `
attribute vec2 aAt;
attribute vec4 aSeed;
uniform float uTime, uGather, uShow, uDist, uPixel, uX;
uniform vec2 uBox, uView;
uniform vec3 uC0, uC1, uC2;
varying vec3 vCol;
varying float vSide, vA, vBlur, vAlong, vPly;
const float TAU = 6.2831853;
float k;
vec3 path(float u) {
  float s = aSeed.x * TAU, q = u - 0.5;
  // Loose: a long lazy line that drifts sideways and comes back at the other edge.
  float z = mix(-1.6, uDist * 0.8, aSeed.z * aSeed.z);
  float near = (uDist - z) / uDist;
  float x = fract(aSeed.y + uTime * (0.006 + 0.012 * aSeed.w)) * 1.5 - 0.75;
  float len = 0.24 + 0.34 * aSeed.w;
  float tilt = (aSeed.x - 0.5) * 1.5;
  vec3 a = vec3(x * uBox.x * near, (fract(aSeed.x * 7.31 + aSeed.y * 3.7) - 0.5) * uBox.y * near * 1.15 + 0.95, z);
  float l = len * uBox.x * near;
  a.x += q * l * cos(tilt);
  a.y += q * l * sin(tilt) + 0.1 * l * sin(q * 5.0 + s + uTime * 0.31) + 0.035 * l * sin(q * 13.0 + s * 3.0 - uTime * 0.23);
  a.z += 0.12 * l * sin(q * 6.0 + s * 2.0 + uTime * 0.19);
  // Wound: a rising turn around the figure that comes closer to it.
  float h = fract(aSeed.w * 5.3 + aSeed.y);
  float r = mix(0.8, 0.17 + 0.09 * (1.0 - smoothstep(0.1, 0.75, h)), smoothstep(0.35, 0.95, k)) * (1.0 + 0.12 * sin(s * 5.0 + q * 4.0));
  float w = s + q * 3.2 + uTime * 0.25 + k * 3.4;
  vec3 b = vec3(uX + r * sin(w), 0.1 + 1.2 * h + q * mix(1.15, 0.6, k) + 0.05 * sin(q * 9.0 + s), r * cos(w) * 0.8);
  return mix(a, b, smoothstep(0.0, 0.7, k));
}
void main() {
  k = clamp(uGather * 1.45 - 0.45 * fract(aSeed.w * 3.1 + aSeed.x), 0.0, 1.0);
  vec4 p = modelViewMatrix * vec4(path(aAt.x), 1.0), n = modelViewMatrix * vec4(path(aAt.x + 0.012), 1.0);
  float d = max(0.2, -p.z);
  vec2 dir = n.xy / max(0.2, -n.z) - p.xy / d;
  dir = length(dir) > 1e-6 ? normalize(dir) : vec2(1.0, 0.0);
  // Away from the plane of the figure a thread is out of focus: wider and thinner in colour.
  vBlur = clamp(abs(d - uDist) / uDist * 1.5 - 0.16, 0.0, 1.0) * (1.0 - k);
  float px = max(1.3 * uPixel, 0.0046 * uView.y / d * (1.0 + 2.8 * vBlur) * (0.75 + 0.6 * aSeed.w));
  gl_Position = projectionMatrix * p;
  gl_Position.xy += vec2(-dir.y, dir.x) * aAt.y * px / uView * gl_Position.w * 2.0;
  // The twist of the yarn shows only on a thread that is wide enough on the screen.
  vPly = smoothstep(2.4, 5.0, px / uPixel) * (1.0 - vBlur);
  vSide = aAt.y; vAlong = aAt.x * (30.0 + 50.0 * aSeed.w);
  float pick = fract(aSeed.x * 11.7 + aSeed.z * 5.1);
  vCol = pick < 0.42 ? uC0 : pick < 0.74 ? uC1 : uC2;
  float ends = smoothstep(0.0, 0.16, aAt.x) * (1.0 - smoothstep(0.84, 1.0, aAt.x));
  float edge = fract(aSeed.y + uTime * (0.006 + 0.012 * aSeed.w));
  edge = mix(smoothstep(0.0, 0.06, edge) * (1.0 - smoothstep(0.94, 1.0, edge)), 1.0, smoothstep(0.0, 0.3, k));
  vA = uShow * ends * edge * mix(1.0, 0.3, vBlur) * (1.0 - smoothstep(0.78, 1.0, k)) * smoothstep(0.25, 1.0, d);
}`;
const frag = /* glsl */ `
varying vec3 vCol;
varying float vSide, vA, vBlur, vAlong, vPly;
void main() {
  float s = abs(vSide);
  float a = vA * (1.0 - smoothstep(mix(0.62, 0.0, vBlur), 1.0, s));
  if (a < 0.004) discard;
  // Two yarns twist around each other.
  float ply = 0.5 + 0.5 * sin(vAlong * 3.0 + vSide * 2.2);
  gl_FragColor = vec4(vCol * mix(0.95, 0.74 + 0.36 * ply, vPly) * (1.06 - 0.3 * s * (1.0 - vBlur)), a);
}`;

export class Strands {
  readonly object: Mesh;
  private readonly g = new InstancedBufferGeometry();
  private readonly m: ShaderMaterial;

  constructor(n: number, segments: number) {
    const at = new Float32Array((segments + 1) * 4), index = new Uint16Array(segments * 6);
    for (let i = 0; i <= segments; i++) at.set([i / segments, -1, i / segments, 1], i * 4);
    for (let i = 0; i < segments; i++) index.set([i * 2, i * 2 + 1, i * 2 + 2, i * 2 + 1, i * 2 + 3, i * 2 + 2], i * 6);
    const seed = new Float32Array(n * 4);
    let s = 20261223;
    const rnd = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
    for (let i = 0; i < seed.length; i++) seed[i] = rnd();
    this.g.setAttribute('aAt', new BufferAttribute(at, 2));
    this.g.setAttribute('position', new BufferAttribute(new Float32Array((segments + 1) * 6), 3));
    this.g.setAttribute('aSeed', new InstancedBufferAttribute(seed, 4));
    this.g.setIndex(new BufferAttribute(index, 1));
    this.g.instanceCount = n;
    this.m = new ShaderMaterial({
      vertexShader: vert, fragmentShader: frag, transparent: true, depthWrite: false, toneMapped: false, side: DoubleSide,
      uniforms: {
        uTime: { value: 0 }, uGather: { value: 0 }, uShow: { value: 0 }, uDist: { value: 5 }, uPixel: { value: 1 }, uX: { value: 0 },
        uBox: { value: new Vector2(8, 5) }, uView: { value: new Vector2(1, 1) },
        uC0: { value: new Color() }, uC1: { value: new Color() }, uC2: { value: new Color() },
      },
    });
    this.object = new Mesh(this.g, this.m);
    this.object.frustumCulled = false;
    this.object.renderOrder = 7;
    this.object.visible = false;
  }

  /** Draw fewer threads on a slow device. */
  limit(n: number): void { this.g.instanceCount = Math.min(this.g.instanceCount, n); }

  /** w, h: size of the picture in device pixels. pixel: device pixels in one CSS pixel. */
  set(show: number, gather: number, x: number, time: number, dist: number, boxW: number, boxH: number, w: number, h: number, pixel: number, colors: readonly [Color, Color, Color]): void {
    const u = this.m.uniforms;
    this.object.visible = show > 0.004 && gather < 0.999;
    if (!this.object.visible) return;
    u.uShow!.value = show; u.uGather!.value = gather; u.uX!.value = x; u.uTime!.value = time; u.uDist!.value = dist; u.uPixel!.value = pixel;
    (u.uBox!.value as Vector2).set(boxW, boxH);
    (u.uView!.value as Vector2).set(w, h);
    (u.uC0!.value as Color).copy(colors[0]).convertLinearToSRGB();
    (u.uC1!.value as Color).copy(colors[1]).convertLinearToSRGB();
    (u.uC2!.value as Color).copy(colors[2]).convertLinearToSRGB();
  }

  dispose(): void { this.g.dispose(); this.m.dispose(); }
}
