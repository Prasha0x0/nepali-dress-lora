// Decides from the measured frames if the picture must get smaller. A slow display is not a slow graphics card: a remote
// screen, a battery saver or a phone in low power mode gives 30 frames in a second, also for an empty page.
export interface PaceState {
  /** Time between two pictures of this display, in ms, measured while nothing is drawn. */
  interval: number;
  /** Slow series in a row. */
  slow: number;
  /** The last cut: the resolution before it, and the median frame that caused it. */
  cut: { dpr: number; median: number } | null;
  /** A smaller picture did not help on this display, so its size stays. */
  settled: boolean;
}
export type PaceStep = { do: 'keep' } | { do: 'tier' } | { do: 'cut'; dpr: number } | { do: 'shadows' } | { do: 'undo'; dpr: number };

export const LOWEST = 0.7;
const KEEP: PaceStep = { do: 'keep' };
export const newPace = (interval = 1000 / 60): PaceState => ({ interval, slow: 0, cut: null, settled: false });

export function median(values: readonly number[]): number {
  const s = [...values].sort((a, b) => a - b);
  return s[s.length >> 1] ?? 0;
}

/** A new measurement of the display. If it is another kind of display, cuts are possible again. */
export function learn(state: PaceState, gaps: readonly number[]): void {
  if (gaps.length < 8) return;
  const next = Math.min(100, Math.max(4, median(gaps)));
  if (Math.abs(next - state.interval) > state.interval * 0.25) { state.settled = false; state.cut = null; state.slow = 0; }
  state.interval = next;
}

/** The time between two pictures when all is well: the first refresh of the display that is not too early for the target. */
export function healthy(interval: number, target: number): number {
  return Math.max(1, Math.ceil((target - 3) / interval)) * interval;
}

/** One series of frames. mid is its median in ms, target the wanted frame time in ms. */
export function judge(state: PaceState, mid: number, target: number, now: { dpr: number; canTier: boolean; shadows: boolean }): PaceStep {
  // Pictures cannot come faster than the display. So this is another display than before.
  if (mid < state.interval * 0.75) learn(state, Array.from({ length: 8 }, () => mid));
  const last = state.cut;
  state.cut = null;
  // The cut before this series must pay: less than 10 percent is no gain.
  if (last && mid > last.median * 0.9) {
    state.settled = true;
    state.slow = 0;
    return { do: 'undo', dpr: last.dpr };
  }
  const good = healthy(state.interval, target);
  // Half a refresh is noise. More than that is a picture that came too late.
  if (mid < good + state.interval * 0.5) { state.slow = 0; return KEEP; }
  // One slow series can have another reason. Two in a row are the device.
  if (++state.slow < 2) return KEEP;
  state.slow = 0;
  if (now.canTier && mid > Math.max(40, good * 1.6)) return { do: 'tier' };
  if (!state.settled && now.dpr > 0.75) {
    state.cut = { dpr: now.dpr, median: mid };
    return { do: 'cut', dpr: Math.max(LOWEST, now.dpr * 0.8) };
  }
  return now.shadows ? { do: 'shadows' } : KEEP;
}
