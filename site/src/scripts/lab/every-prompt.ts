export function mount(root: HTMLElement): void {
  const dress = root.querySelector<HTMLSelectElement>('[data-filter="dress"]')!;
  const language = root.querySelector<HTMLSelectElement>('[data-filter="lang"]')!;
  const order = root.querySelector<HTMLSelectElement>('[data-order]')!;
  const plot = root.querySelector<HTMLElement>('[data-rows]')!;
  const rows = Array.from(plot.querySelectorAll<HTMLButtonElement>('[data-number]'));
  const details = root.querySelector<HTMLDetailsElement>('.lab-prompt-table')!;
  const table = details.querySelector('table')!;
  const detail = root.querySelector<HTMLElement>('#lab-prompt-detail')!;
  const detailTable = detail.querySelector('table')!;
  const total = root.querySelector<HTMLElement>('[data-total]')!;
  const records = new Map(
    Array.from(table.tBodies, body => [body.dataset.record!, body] as const),
  );
  let selected: HTMLButtonElement | undefined;
  let visible: HTMLButtonElement[] = [];

  function select(button: HTMLButtonElement): void {
    if (selected === button) return;
    const record = records.get(button.dataset.number!)!;
    if (selected) {
      selected.setAttribute('aria-pressed', 'false');
      selected.tabIndex = -1;
    }
    selected = button;
    button.setAttribute('aria-pressed', 'true');
    button.tabIndex = 0;
    const body = record.cloneNode(true) as HTMLTableSectionElement;
    body.hidden = false;
    body.removeAttribute('data-record');
    detailTable.tBodies[0]!.replaceWith(body);
    detail.hidden = false;
  }

  function update(): void {
    visible = rows.filter(button =>
      (!dress.value || dress.value === button.dataset.dress) &&
      (!language.value || language.value === button.dataset.lang),
    );
    if (order.value === 'gain') {
      visible.sort((a, b) => Number(b.dataset.gain) - Number(a.dataset.gain));
    }
    const buttons = document.createDocumentFragment();
    const bodies = document.createDocumentFragment();
    for (const button of visible) {
      button.tabIndex = button === selected ? 0 : -1;
      buttons.append(button);
      bodies.append(records.get(button.dataset.number!)!);
    }
    plot.replaceChildren(buttons);
    table.replaceChildren(...Array.from(table.children).filter(child => child.tagName === 'CAPTION'), bodies);
    if (visible.length) {
      if (!selected || !visible.includes(selected)) select(visible[0]!);
    } else {
      if (selected) selected.setAttribute('aria-pressed', 'false');
      selected = undefined;
      detail.hidden = true;
    }
    total.textContent = visible.length
      ? `${visible.length} ${visible.length === 1 ? 'prompt' : 'prompts'} shown`
      : 'No prompts match these choices.';
    plot.scrollTop = 0;
  }

  for (const button of rows) {
    button.addEventListener('focus', () => select(button));
    button.addEventListener('click', () => select(button));
    button.addEventListener('pointerenter', event => {
      if (event.pointerType === 'mouse' && !plot.contains(document.activeElement)) select(button);
    });
    button.addEventListener('keydown', event => {
      const index = visible.indexOf(button);
      let target: HTMLButtonElement | undefined;
      switch (event.key) {
        case 'ArrowDown': target = visible[Math.min(visible.length - 1, index + 1)]; break;
        case 'ArrowUp': target = visible[Math.max(0, index - 1)]; break;
        case 'Home': target = visible[0]; break;
        case 'End': target = visible[visible.length - 1]; break;
        default: return;
      }
      event.preventDefault();
      target?.focus();
    });
  }
  for (const control of [dress, language, order]) control.addEventListener('change', update);
  update();
  details.open = false;
}
