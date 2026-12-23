import {
  BufferGeometry,
  Color,
  Float32BufferAttribute,
  GLSL3,
  Mesh,
  ShaderMaterial,
} from 'three';

const vertexShader = /* glsl */ `
out vec2 vScreen;
void main() {
  vScreen = position.xy * 0.5 + 0.5;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

const fragmentShader = /* glsl */ `
precision highp float;

uniform float uEdge;
uniform float uHalf;
uniform float uAspect;
uniform float uTime;
uniform vec3 uWarp;
uniform vec3 uWeft;
uniform vec3 uAccent;

in vec2 vScreen;
out vec4 clothColor;

const float TAU = 6.28318530718;

float noiseKey(float n) {
  float p = fract(n * 0.1031);
  p *= p + 33.33;
  return fract(p * (p + p));
}

struct Yarn {
  float index;
  float alpha;
  float light;
  float accent;
};

// q is the transverse coordinate in thread pitches. Along is measured
// in the same units so that a turn of the yarn stays round on wide screens.
Yarn evaluateEnd(float index, float q, float along, float travel,
                 float stage, float family, float footprint, float axialPixel) {
  float seed = noiseKey(index + 171.0 * family + 419.0);
  float wound = smoothstep(seed * 0.26, 0.72 + seed * 0.22, stage);
  float loose = 1.0 - wound;
  float phase = TAU * seed;
  float wave = sin(along * 0.12 + phase + uTime * 1.8);
  float center = index + 0.5 + (seed - 0.5) * 0.13 + loose * wave * 0.33;
  float delta = q - center;
  float radius = mix(0.17, 0.48, wound) + (seed - 0.5) * 0.048;
  float edge = max(0.012, footprint * 0.57);
  float cover = 1.0 - smoothstep(radius - edge, radius + edge, abs(delta));

  // Short lengths of loose yarn catch up with the long feeding end.
  // Their tips meet as the loom takes up the slack.
  float segment = along / 8.0 + seed * 6.0 + loose * (2.0 + seed);
  float segmentKey = noiseKey(floor(segment) + seed * 371.0);
  float tipDistance = abs(fract(segment) - 0.5);
  float reach = mix(0.09 + segmentKey * 0.19, 0.55, wound);
  float tipAA = min(0.045, max(0.008, axialPixel / 8.0));
  cover *= 1.0 - smoothstep(reach - tipAA, reach + tipAA, tipDistance);

  float entry = mix(travel, 1.0 - travel, step(0.5, seed));
  float feed = wound * 1.18 - entry;
  cover *= smoothstep(-0.025, 0.075, feed) * smoothstep(0.0, 0.045, wound);

  float crossSection = clamp(delta / radius, -1.0, 1.0);
  float crown = sqrt(max(0.0, 1.0 - crossSection * crossSection));
  float lighting = 0.57 + 0.48 * crown - 0.09 * crossSection;
  float spin = along * 0.72 + phase + crossSection * 2.8;
  lighting += 0.062 * sin(spin) * crown;
#if WEAVE_DETAIL >= 1
  float ply = spin * 3.0 + crossSection * 5.0;
  float plyPixel = axialPixel * 2.16 + footprint * 13.4 / radius;
  lighting += 0.075 * cos(ply) * crown * (1.0 - smoothstep(1.3, 3.14, plyPixel));
#endif
#if WEAVE_DETAIL >= 2
  lighting += 0.032 * sin(along * 2.3 + phase * 3.0) * crown
            * (1.0 - smoothstep(0.6, 1.3, axialPixel));
#endif
  float repeatAt = mod(index + family * 7.0, 31.0);
  float accent = max(1.0 - step(2.0, repeatAt), 1.0 - step(0.5, abs(repeatAt - 4.0)));
  return Yarn(index, cover, lighting * (0.93 + seed * 0.12), accent);
}

Yarn yarnAt(float across, float along, float travel, float stage, float family) {
  float slack = 1.0 - smoothstep(0.08, 0.91, stage);
  float angle = along * 0.045 + family * 2.8;
  float q = across + slack * (3.6 * sin(angle + uTime)
                          + 1.2 * sin(angle * 2.6 - uTime * 0.7));
  float first = floor(q - 0.5);
  float footprint = fwidth(q);
  float axialPixel = fwidth(along);
  Yarn left = evaluateEnd(first, q, along, travel, stage, family, footprint, axialPixel);
  Yarn right = evaluateEnd(first + 1.0, q, along, travel, stage, family, footprint, axialPixel);
  if (right.alpha > left.alpha) return right;
  return left;
}

void main() {
  // The cloth is a band. It is tight at the middle and has loose thread at both edges.
  float closure = clamp(1.0 - abs(vScreen.y - uEdge) / uHalf, 0.0, 1.0);
  if (closure <= 0.0) discard;
  vec2 loom = vec2(vScreen.x * uAspect, vScreen.y - uEdge) * 150.0;
  Yarn warp = yarnAt(loom.x, loom.y, 0.5, smoothstep(0.0, 0.5, closure), 0.0);
  Yarn weft = yarnAt(loom.y, loom.x, 0.5, smoothstep(0.12, 0.62, closure), 1.0);

  vec3 warpDye = mix(uWarp, uAccent, warp.accent * 0.92);
  vec3 weftDye = mix(uWeft, uAccent, weft.accent * 0.86);
  // Account for both covered fractions. At a crossing, parity assigns
  // the shared area to the thread passing over its neighbour.
  float sharedArea = warp.alpha * weft.alpha;
  float warpOnTop = 1.0 - mod(warp.index + weft.index, 2.0);
  float warpArea = warp.alpha - sharedArea * (1.0 - warpOnTop);
  float weftArea = weft.alpha - sharedArea * warpOnTop;
  float covered = clamp(warpArea + weftArea, 0.0, 1.0);
  float warpLight = warp.light * (1.0 - 0.25 * (1.0 - warpOnTop) * weft.alpha);
  float weftLight = weft.light * (1.0 - 0.25 * warpOnTop * warp.alpha);

  // The deep fibre visible between yarns fills the last pinholes.
  float interstice = (1.0 - covered) * smoothstep(0.42, 0.75, closure);
  float alpha = covered + interstice;
  vec3 pigment = warpDye * warpLight * warpArea + weftDye * weftLight * weftArea
               + mix(uWarp, uWeft, 0.5) * 0.30 * interstice;
  clothColor = linearToOutputTexel(vec4(pigment / max(alpha, 0.00001), alpha));
}
`;

/** Half the height of the woven band, as a part of the screen height. */
export const WEAVE_HALF = 0.05;

/** The woven band between two places. It moves up with the scroll: the old place is above it, the new one below. */
export class WeaveTransition {
  private readonly uniforms = {
    uEdge: { value: 0 },
    uHalf: { value: WEAVE_HALF },
    uAspect: { value: 1 },
    uTime: { value: 0 },
    uWarp: { value: new Color() },
    uWeft: { value: new Color() },
    uAccent: { value: new Color() },
  };

  readonly mesh: Mesh<BufferGeometry, ShaderMaterial>;

  constructor(detail: 0 | 1 | 2) {
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new Float32BufferAttribute([
      -1, -1, 0,
       3, -1, 0,
      -1,  3, 0,
    ], 3));

    const material = new ShaderMaterial({
      glslVersion: GLSL3,
      vertexShader,
      fragmentShader,
      defines: { WEAVE_DETAIL: detail },
      uniforms: this.uniforms,
      transparent: true,
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
    });

    this.mesh = new Mesh(geometry, material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 1000;
    this.mesh.visible = false;
  }

  /** edge is the middle of the band: 0 is the bottom of the screen, 1 is the top. half is half its height. */
  set(edge: number, a: Color, b: Color, c: Color, aspect: number, time: number, half = WEAVE_HALF): void {
    this.uniforms.uHalf.value = half;
    this.uniforms.uEdge.value = edge;
    this.uniforms.uWarp.value.copy(a);
    this.uniforms.uWeft.value.copy(b);
    this.uniforms.uAccent.value.copy(c);
    this.uniforms.uAspect.value = Number.isFinite(aspect) && aspect > 0 ? aspect : 1;
    this.uniforms.uTime.value = Number.isFinite(time) ? time : 0;
    this.mesh.visible = edge > -half && edge < 1 + half;
  }

  dispose(): void {
    this.mesh.removeFromParent();
    this.mesh.geometry.dispose();
    this.mesh.material.dispose();
  }
}
