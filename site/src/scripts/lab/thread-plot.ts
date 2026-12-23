// The chart of piece 3 as SVG markup. The page draws it for people without scripts, the browser draws it again for its width.
export interface Thread { number: number; dress: string; app: number; sd15: number; klein: number }

export function threadPlot(threads: readonly Thread[], width: number, height: number, selected = 0): string {
  const left = 26, right = 8, top = 16, bottom = 16;
  const step = (width - left - right) / threads.length;
  const y = (score: number) => (top + (5 - score) / 4 * (height - top - bottom)).toFixed(1);
  const mark = Math.min(6, Math.max(2.2, step * .36));
  let out = '';
  for (const score of [1, 2, 3, 4, 5]) {
    out += `<path class="plot-line" d="M${left} ${y(score)}H${width - right}"/><text class="plot-digit" x="2" y="${Number(y(score)) + 5}">${score}</text>`;
  }
  threads.forEach((t, i) => {
    const x = left + (i + .5) * step;
    const at = x.toFixed(1);
    const on = t.number === selected;
    if (on) out += `<rect class="plot-chosen" x="${(x - Math.max(step, 9) / 2).toFixed(1)}" y="4" width="${Math.max(step, 9).toFixed(1)}" height="${height - 8}"/>`;
    const m = on ? mark + 1.5 : mark;
    const d = Number(y(t.sd15));
    out += `<g class="plot-${t.dress}${on ? ' is-on' : ''}"><path class="plot-thread" d="M${at} ${y(t.app)}V${y(t.klein)}"/>`
      + `<circle class="plot-app" cx="${at}" cy="${y(t.app)}" r="${m.toFixed(1)}"/>`
      + `<path class="plot-sd15" d="M${at} ${(d - m).toFixed(1)}l${m.toFixed(1)} ${m.toFixed(1)}l-${m.toFixed(1)} ${m.toFixed(1)}l-${m.toFixed(1)} -${m.toFixed(1)}z"/>`
      + `<rect class="plot-klein" x="${(x - m).toFixed(1)}" y="${(Number(y(t.klein)) - m).toFixed(1)}" width="${(2 * m).toFixed(1)}" height="${(2 * m).toFixed(1)}"/></g>`;
  });
  return out;
}

/** The place in the list that lies under a point of the chart. */
export const threadAt = (x: number, width: number, count: number): number =>
  Math.min(count - 1, Math.max(0, Math.floor((x - 26) / (width - 34) * count)));
