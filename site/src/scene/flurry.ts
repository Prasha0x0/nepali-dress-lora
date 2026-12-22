// Snow and lamp-lit motes. Positions wrap in a box in the vertex shader, so nothing is uploaded per frame.
import { BufferAttribute, BufferGeometry, Color, Points, ShaderMaterial } from 'three';

const vert = /* glsl */ `
attribute vec3 position2;
uniform float uTime, uScale, uFall, uWind, uAmount, uDepth;
varying float vA;
void main() {
  vec3 p = position2;
  float sp = 0.6 + 0.8 * fract(position2.x * 71.3);
  p.y = fract(position2.y - uTime * uFall * sp);
  p.x = fract(position2.x + uTime * uWind * sp + sin(uTime * 0.4 * sp + position2.z * 40.0) * 0.012);
  vec3 w = vec3((p.x - 0.5) * 11.0, p.y * 6.2 - 0.6, (0.5 - p.z) * uDepth);
  vec4 mv = modelViewMatrix * vec4(w, 1.0);
  gl_Position = projectionMatrix * mv;
  float z = -mv.z;
  gl_PointSize = clamp((0.012 + 0.018 * fract(position2.y * 37.0)) * uScale / z, 1.0, 26.0);
  vA = smoothstep(0.3, 1.4, z) * step(fract(position2.z * 53.0), uAmount) * smoothstep(0.0, 0.06, p.y) * smoothstep(1.0, 0.9, p.y);
}`;
const frag = /* glsl */ `
uniform vec3 uColor;
uniform float uSoft;
varying float vA;
void main() {
  float d = length(gl_PointCoord - 0.5) * 2.0;
  float a = (1.0 - smoothstep(uSoft, 1.0, d)) * vA;
  if (a < 0.01) discard;
  gl_FragColor = vec4(uColor, a);
}`;

export class Flurry {
  readonly object: Points;
  private readonly g = new BufferGeometry();
  private readonly m: ShaderMaterial;
  constructor(n: number) {
    const a = new Float32Array(n * 3);
    let s = 20261222;
    const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
    for (let i = 0; i < a.length; i++) a[i] = rnd();
    this.g.setAttribute('position2', new BufferAttribute(a, 3));
    this.g.setAttribute('position', new BufferAttribute(new Float32Array(n * 3), 3));
    this.m = new ShaderMaterial({
      vertexShader: vert, fragmentShader: frag, transparent: true, depthWrite: false, toneMapped: false,
      uniforms: {
        uTime: { value: 0 }, uScale: { value: 800 }, uFall: { value: 0.05 }, uWind: { value: 0.01 }, uAmount: { value: 0 }, uDepth: { value: 9 },
        uColor: { value: new Color('#ffffff') }, uSoft: { value: 0.2 },
      },
    });
    this.object = new Points(this.g, this.m);
    this.object.frustumCulled = false;
    this.object.renderOrder = 6;
  }
  set(time: number, scale: number, snow: number, motes: number, depth: number): void {
    const u = this.m.uniforms;
    const isSnow = snow >= motes;
    u.uTime!.value = time;
    u.uScale!.value = scale * (isSnow ? 1 : 0.55);
    u.uFall!.value = isSnow ? 0.055 : -0.008;
    u.uWind!.value = isSnow ? 0.012 : 0.004;
    u.uAmount!.value = Math.max(snow, motes * 0.35);
    u.uDepth!.value = depth;
    (u.uColor!.value as Color).set(isSnow ? '#eef4ff' : '#ffd49a').convertLinearToSRGB();
    u.uSoft!.value = isSnow ? 0.25 : 0;
    this.object.visible = u.uAmount!.value > 0.01;
  }
  dispose(): void { this.g.dispose(); this.m.dispose(); }
}
