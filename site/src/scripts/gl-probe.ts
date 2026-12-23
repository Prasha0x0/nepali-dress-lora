// Asks for a WebGL context in a worker. On a device without a graphics card, the answer takes long, and the page must not
// wait for it. The page makes its own context only after a good answer.
export interface Probe {
  /** yes: a usable graphics card. no: only a slow one or a copy in software. unknown: this browser cannot say it here. */
  gl: 'yes' | 'no' | 'unknown';
}
const scope = self as unknown as { onmessage: ((e: MessageEvent<WebGLContextAttributes>) => void) | null; postMessage(m: Probe): void };

scope.onmessage = ({ data }) => {
  let refused = false, answer: Probe['gl'] = 'unknown';
  try {
    const canvas = new OffscreenCanvas(1, 1);
    // Only a real refusal sends this event. A browser without WebGL in workers sends nothing.
    canvas.addEventListener('webglcontextcreationerror', () => { refused = true; });
    const gl = canvas.getContext('webgl2', data) as WebGL2RenderingContext | null;
    if (gl) {
      const info = gl.getExtension('WEBGL_debug_renderer_info');
      const card = String(gl.getParameter(info?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER));
      answer = /swiftshader|llvmpipe|softpipe|basic render|software rasterizer/i.test(card) ? 'no' : 'yes';
      gl.getExtension('WEBGL_lose_context')?.loseContext();
    } else if (refused) answer = 'no';
  } catch { /* unknown */ }
  scope.postMessage({ gl: answer });
};
