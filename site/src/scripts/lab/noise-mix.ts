/** Fills the list with samples of a normal distribution. The same seed gives the same noise. */
export function fillGaussian(samples: Float32Array, seed: number): void {
  let state = seed >>> 0;
  function uniform(): number {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return (state + 0.5) / 4294967296;
  }
  for (let i = 0; i < samples.length; i += 2) {
    const radius = Math.sqrt(-2 * Math.log(uniform()));
    const angle = 2 * Math.PI * uniform();
    samples[i] = radius * Math.cos(angle);
    if (i + 1 < samples.length) samples[i + 1] = radius * Math.sin(angle);
  }
}

/** x_t = (1 - t) x + t noise for each colour of each pixel. A pixel starts between -1 and 1. */
export function mix(out: Uint8ClampedArray, clean: ArrayLike<number>, noise: Float32Array, t: number): void {
  for (let i = 0, n = 0; i < out.length; i += 4) {
    for (let channel = 0; channel < 3; channel++, n++) {
      const x = clean[i + channel]! / 127.5 - 1;
      // Only the picture on the screen is cut to its range. The samples stay as they are.
      out[i + channel] = ((1 - t) * x + t * noise[n]! + 1) * 127.5;
    }
    out[i + 3] = 255;
  }
}
