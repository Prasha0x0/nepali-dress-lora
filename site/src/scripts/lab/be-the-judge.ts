const sessionSize = 6;

function draw(cards: readonly HTMLTemplateElement[]): HTMLTemplateElement[] {
  const pool = [...cards];
  const hand: HTMLTemplateElement[] = [];
  while (pool.length && hand.length < sessionSize) {
    const index = Math.floor(Math.random() * pool.length);
    hand.push(pool.splice(index, 1)[0]!);
  }
  return hand;
}

export function mount(root: HTMLElement): void {
  const cards = Array.from(root.querySelectorAll<HTMLTemplateElement>('template[data-judge-card]'));
  const portrait = root.querySelector<HTMLElement>('[data-portrait]')!;
  const count = root.querySelector<HTMLElement>('[data-count]')!;
  const dress = root.querySelector<HTMLElement>('[data-dress]')!;
  const prompt = root.querySelector<HTMLElement>('[data-prompt]')!;
  const form = root.querySelector<HTMLFormElement>('[data-rating]')!;
  const review = root.querySelector<HTMLElement>('[data-result]')!;
  const summary = root.querySelector<HTMLElement>('[data-summary]')!;
  const next = root.querySelector<HTMLButtonElement>('[data-next]')!;
  const totals = new Map<string, number>();
  const format = new Intl.NumberFormat('en', { maximumFractionDigits: 2 });
  const exercise = root.querySelector<HTMLElement>('[data-exercise]')!;
  const stitches = root.querySelector<HTMLElement>('[data-stitches]')!;
  let hand = draw(cards);
  let index = 0;
  let visitorTotal = 0;

  function show(): void {
    const card = hand[index]!;
    const image = card.content.querySelector('img')!;
    portrait.replaceChildren(image.cloneNode(true));
    count.textContent = `Picture ${index + 1} of ${hand.length}`;
    dress.textContent = card.dataset.dress ?? '';
    prompt.textContent = card.dataset.meaning ?? '';
    stitches.replaceChildren(...hand.map((_, i) => {
      const stitch = document.createElement('li');
      if (i < index) stitch.dataset.state = 'yes';
      stitch.toggleAttribute('data-now', i === index);
      return stitch;
    }));
    form.reset();
    form.hidden = false;
    review.hidden = true;
    summary.hidden = true;
    next.hidden = true;
  }

  function finish(): void {
    const title = document.createElement('h4');
    title.textContent = `Average dress scores across your ${hand.length} pictures`;
    const list = document.createElement('ul');
    for (const [name, total] of [['You', visitorTotal] as const, ...totals.entries()]) {
      const line = document.createElement('li');
      line.textContent = `${name} · ${format.format(total / hand.length)}`;
      list.append(line);
    }
    summary.replaceChildren(title, list);
    summary.hidden = false;
  }

  form.addEventListener('submit', event => {
    event.preventDefault();
    if (form.hidden || !form.reportValidity()) return;
    const selected = form.querySelector<HTMLInputElement>('input:checked');
    if (!selected) return;
    const score = Number(selected.value);
    visitorTotal += score;
    const marks: { name: string; score: number }[] = [];
    const notes = hand[index]!.content.querySelector<HTMLElement>('[data-review]')!;
    for (const rater of notes.querySelectorAll<HTMLElement>('[data-rater]')) {
      const name = rater.dataset.rater!;
      const mark = Number(rater.dataset.score);
      marks.push({ name, score: mark });
      totals.set(name, (totals.get(name) ?? 0) + mark);
    }
    const yours = document.createElement('p');
    const far = Math.max(...marks.map(mark => Math.abs(mark.score - score)));
    yours.textContent = (far === 0 ? exercise.dataset.same : far < 2 ? exercise.dataset.near : exercise.dataset.far) ?? '';
    review.replaceChildren(ruler(score, marks), yours, notes.cloneNode(true));
    form.hidden = true;
    review.hidden = false;
    const last = index + 1 === hand.length;
    if (last) finish();
    next.textContent = last ? 'Judge another set' : 'Next picture';
    next.hidden = false;
    review.focus({ preventScroll: true });
  });

  next.addEventListener('click', () => {
    index++;
    if (index === hand.length) {
      index = 0;
      hand = draw(cards);
      visitorTotal = 0;
      totals.clear();
    }
    show();
    dress.focus({ preventScroll: true });
    if (portrait.getBoundingClientRect().top < 0) portrait.scrollIntoView({ block: 'start' });
  });
  show();
}

/** A ruler from 1 to 5: the visitor's mark above it, the marks of the raters below it. */
function ruler(score: number, raters: readonly { name: string; score: number }[]): SVGSVGElement {
  const x = (value: number) => 60 + (value - 1) * 120;
  const below = new Map<number, string[]>();
  for (const rater of raters) below.set(rater.score, [...(below.get(rater.score) ?? []), rater.name.replace(' model', '')]);
  const anchor = (value: number) => (value === 1 ? 'start' : value === 5 ? 'end' : 'middle');
  const shift = (value: number) => (value === 1 ? -30 : value === 5 ? 30 : 0);
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 600 190');
  svg.setAttribute('class', 'mark-ruler');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', [`You, ${score}`, ...raters.map(rater => `${rater.name}, ${rater.score}`)].join('. '));
  svg.innerHTML = `<rect class="tape" x="20" y="72" width="560" height="42"/>`
    + `<path class="tape-ticks" d="${[1, 2, 3, 4, 5].map(value => `M${x(value)} 72v12M${x(value)} 102v12`).join('')}${[1, 2, 3, 4].map(value => `M${x(value) + 60} 72v7`).join('')}"/>`
    + [1, 2, 3, 4, 5].map(value => `<text class="tape-digit" x="${x(value)}" y="101" text-anchor="middle">${value}</text>`).join('')
    + `<g class="mark-you"><path d="M${x(score)} 72V38"/><circle cx="${x(score)}" cy="66" r="8"/><text x="${x(score) + shift(score)}" y="28" text-anchor="${anchor(score)}">You</text></g>`
    + Array.from(below, ([value, names]) => `<g class="mark-rater"><path d="M${x(value)} 114v32"/><circle cx="${x(value)}" cy="120" r="8"/><text x="${x(value) + shift(value)}" y="174" text-anchor="${anchor(value)}">${names.join(' + ')}</text></g>`).join('');
  return svg;
}
