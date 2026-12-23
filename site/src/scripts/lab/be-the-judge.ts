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
    const notes = hand[index]!.content.querySelector<HTMLElement>('[data-review]')!;
    for (const rater of notes.querySelectorAll<HTMLElement>('[data-rater]')) {
      const name = rater.dataset.rater!;
      totals.set(name, (totals.get(name) ?? 0) + Number(rater.dataset.score));
    }
    const yours = document.createElement('p');
    yours.textContent = `Your dress score was ${score}.`;
    review.replaceChildren(yours, notes.cloneNode(true));
    form.hidden = true;
    review.hidden = false;
    const last = index + 1 === hand.length;
    if (last) finish();
    next.textContent = last ? 'Judge another set' : 'Next picture';
    next.hidden = false;
    review.focus();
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
    dress.focus();
  });
  show();
}
