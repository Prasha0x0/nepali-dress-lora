import { threadAt, threadPlot, type Thread } from './thread-plot';

export function mount(root: HTMLElement): void {
  const find = <T extends Element>(selector: string) => root.querySelector<T>(selector)!;
  const dress = find<HTMLSelectElement>('[data-filter="dress"]');
  const language = find<HTMLSelectElement>('[data-filter="lang"]');
  const order = find<HTMLSelectElement>('[data-order]');
  const plot = find<SVGSVGElement>('[data-plot]');
  const choose = find<HTMLInputElement>('[data-choose]');
  const steps = Array.from(root.querySelectorAll<HTMLButtonElement>('[data-step]'));
  const table = find<HTMLTableElement>('.lab-prompt-table table');
  const records = Array.from(table.tBodies, (body) => {
    const { record, app, sd15, klein, dress: id } = body.dataset;
    const thread: Thread = { number: Number(record), dress: id!, app: Number(app), sd15: Number(sd15), klein: Number(klein) };
    return { body, thread };
  });
  let visible = records;
  let selected = records[0]!;
  let width = 0;

  function draw(): void {
    if (!width) return;
    const height = Math.round(Math.min(400, Math.max(250, width * .36)));
    plot.setAttribute('viewBox', `0 0 ${width} ${height}`);
    plot.innerHTML = threadPlot(visible.map(record => record.thread), width, height, selected.thread.number);
  }

  function select(index: number): void {
    const next = visible[Math.min(visible.length - 1, Math.max(0, index))];
    if (!next) return;
    selected = next;
    const at = visible.indexOf(next);
    choose.value = String(at + 1);
    const name = next.body.querySelector('small')!.textContent!;
    const words = next.body.querySelector<HTMLElement>('[data-words]')!;
    choose.setAttribute('aria-valuetext', `${name}. ${words.textContent}`);
    find('[data-card-name]').textContent = name;
    const prompt = find<HTMLElement>('[data-card-prompt]');
    prompt.textContent = words.textContent;
    prompt.lang = words.lang;
    find('[data-card-meaning]').textContent = next.body.querySelector('.lab-meaning')?.textContent ?? '';
    find('[data-card-scores]').replaceChildren(...Array.from(next.body.querySelectorAll('[data-scores]'), line => line.cloneNode(true)));
    for (const step of steps) step.disabled = !visible[at + Number(step.dataset.step)];
    draw();
  }

  function update(): void {
    visible = records.filter(({ body }) =>
      (!dress.value || dress.value === body.dataset.dress) && (!language.value || language.value === body.dataset.lang));
    if (order.value === 'gain') visible.sort((a, b) => (b.thread.klein - b.thread.app) - (a.thread.klein - a.thread.app));
    for (const { body } of records) body.hidden = true;
    for (const { body } of visible) { body.hidden = false; table.append(body); }
    choose.max = String(visible.length);
    find('[data-total]').textContent = `${visible.length} ${visible.length === 1 ? 'prompt' : 'prompts'} shown`;
    select(Math.max(0, visible.indexOf(selected)));
  }

  function point(event: PointerEvent): void {
    const box = plot.getBoundingClientRect();
    select(threadAt(event.clientX - box.left, box.width, visible.length));
  }
  plot.addEventListener('pointerdown', (event) => { plot.setPointerCapture(event.pointerId); point(event); });
  plot.addEventListener('pointermove', (event) => {
    if (event.buttons || event.pointerType === 'mouse') point(event);
  });
  choose.addEventListener('input', () => select(choose.valueAsNumber - 1));
  for (const step of steps) step.addEventListener('click', () => select(visible.indexOf(selected) + Number(step.dataset.step)));
  for (const control of [dress, language, order]) control.addEventListener('change', update);
  new ResizeObserver(([entry]) => {
    const next = Math.round(entry!.contentRect.width);
    if (next && next !== width) { width = next; draw(); }
  }).observe(plot);
  update();
}
