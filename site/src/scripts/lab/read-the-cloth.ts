export function mount(root: HTMLElement): void {
  const cards = Array.from(root.querySelectorAll<HTMLTemplateElement>('template[data-cloth-card]'));
  const choices = Array.from(root.querySelectorAll<HTMLButtonElement>('[data-answer]'));
  const stitches = Array.from(root.querySelectorAll<HTMLElement>('[data-stitches] li'));
  const picture = root.querySelector<HTMLElement>('[data-picture]')!;
  const far = root.querySelector<HTMLElement>('[data-far]')!;
  const whole = root.querySelector<HTMLElement>('[data-whole]')!;
  const count = root.querySelector<HTMLElement>('[data-count]')!;
  const question = root.querySelector<HTMLElement>('[data-question]')!;
  const feedback = root.querySelector<HTMLElement>('[data-feedback]')!;
  const next = root.querySelector<HTMLButtonElement>('[data-next]')!;
  let index = 0;
  let correct = 0;
  let answered = false;

  function updateCount(): void {
    count.textContent = `Detail ${index + 1} of ${cards.length} · ${correct} correct`;
  }

  function show(): void {
    const card = cards[index]!;
    answered = false;
    picture.replaceChildren(card.content.cloneNode(true));
    delete far.dataset.open;
    // The figure loads behind the cloth. It gets its name when the cloth opens.
    const figure = new Image(1100, 1650);
    figure.alt = '';
    figure.src = card.dataset.wholeSrc ?? '';
    whole.hidden = true;
    whole.replaceChildren(figure);
    feedback.hidden = true;
    next.hidden = true;
    for (const choice of choices) {
      choice.disabled = false;
      choice.removeAttribute('data-correct');
      choice.removeAttribute('data-wrong');
    }
    stitches.forEach((stitch, i) => {
      stitch.toggleAttribute('data-now', i === index);
      if (index === 0) delete stitch.dataset.state;
    });
    updateCount();
  }

  for (const choice of choices) {
    choice.addEventListener('click', () => {
      if (answered) return;
      answered = true;
      const { dress, name, part, reason, wholeAlt } = cards[index]!.dataset;
      const match = choice.dataset.answer === dress;
      if (match) correct++;
      for (const button of choices) {
        button.disabled = true;
        button.toggleAttribute('data-correct', button.dataset.answer === dress);
        button.toggleAttribute('data-wrong', button === choice && !match);
      }
      stitches[index]!.dataset.state = match ? 'yes' : 'no';
      whole.querySelector('img')!.alt = wholeAlt ?? '';
      whole.hidden = false;
      far.dataset.open = '';
      const title = document.createElement('strong');
      title.textContent = match ? `Yes. ${name}.` : `This one is ${name}.`;
      const explanation = document.createElement('p');
      explanation.append(Object.assign(document.createElement('b'), { textContent: `${part}. ` }), reason ?? '');
      feedback.replaceChildren(title, explanation);
      const last = index + 1 === cards.length;
      if (last) {
        const result = document.createElement('p');
        result.textContent = `You recognised ${correct} of ${cards.length} details.`;
        feedback.append(result);
      }
      updateCount();
      next.textContent = last ? 'Read the cloth again' : 'Next detail';
      feedback.hidden = false;
      next.hidden = false;
      feedback.focus({ preventScroll: true });
    });
  }
  next.addEventListener('click', () => {
    index = (index + 1) % cards.length;
    if (index === 0) correct = 0;
    show();
    question.focus({ preventScroll: true });
    if (picture.getBoundingClientRect().top < 0) picture.scrollIntoView({ block: 'start' });
  });
  show();
}
