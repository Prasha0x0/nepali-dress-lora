export function mount(root: HTMLElement): void {
  const cards = Array.from(root.querySelectorAll<HTMLTemplateElement>('template[data-cloth-card]'));
  const choices = Array.from(root.querySelectorAll<HTMLButtonElement>('[data-answer]'));
  const picture = root.querySelector<HTMLElement>('[data-picture]')!;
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
    feedback.hidden = true;
    next.hidden = true;
    for (const choice of choices) {
      choice.disabled = false;
      choice.removeAttribute('data-correct');
    }
    updateCount();
  }

  for (const choice of choices) {
    choice.addEventListener('click', () => {
      if (answered) return;
      answered = true;
      const { dress, name, part, reason } = cards[index]!.dataset;
      const match = choice.dataset.answer === dress;
      if (match) correct++;
      for (const button of choices) {
        button.disabled = true;
        button.toggleAttribute('data-correct', button.dataset.answer === dress);
      }
      const title = document.createElement('strong');
      title.textContent = `${match ? 'Yes.' : `This one is ${name}.`} ${part}${match ? ` · ${name}` : ''}`;
      const explanation = document.createElement('p');
      explanation.textContent = reason ?? '';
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
      feedback.focus();
    });
  }
  next.addEventListener('click', () => {
    index = (index + 1) % cards.length;
    if (index === 0) correct = 0;
    show();
    question.focus();
  });
  show();
}
