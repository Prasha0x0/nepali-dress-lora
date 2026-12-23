function startTalk(root: HTMLElement): void {
  function required<T extends HTMLElement>(selector: string): T {
    const element = root.querySelector<T>(selector);
    if (!element) throw new Error(`Missing talk element ${selector}`);
    return element;
  }

  const slides = Array.from(root.querySelectorAll<HTMLElement>('[data-slide]'));
  const stage = required('.talk-stage');
  const tools = required('[data-controls]');
  const rail = required('[data-rail]');
  const progress = required<HTMLInputElement>('#talk-progress');
  const previous = required<HTMLButtonElement>('[data-action="prev"]');
  const next = required<HTMLButtonElement>('[data-action="next"]');
  const full = required<HTMLButtonElement>('[data-action="full"]');
  const dialog = required<HTMLDialogElement>('.talk-dialog');
  const panelTitle = required('#talk-panel-title');
  const notes = required('[data-panel="notes"]');
  const panels = Array.from(dialog.querySelectorAll<HTMLElement>('[data-panel]'));
  const jumps = Array.from(dialog.querySelectorAll<HTMLAnchorElement>('[data-jump]'));
  const position = required('[data-position]');
  const status = required('[data-status]');
  const interactive = 'a,button,input,select,textarea,summary,[contenteditable]:not([contenteditable="false"]),[role="slider"]';
  let index = -1;

  function hashIndex(): number {
    return Math.max(0, slides.findIndex(slide => `#${slide.id}` === location.hash));
  }

  function display(value: number, focus: boolean): void {
    const slide = slides[value];
    if (!slide) return;
    if (dialog.open) dialog.close();
    index = value;
    slides.forEach((item, i) => { item.hidden = i !== value; });
    jumps.forEach((link, i) => {
      if (i === value) link.setAttribute('aria-current', 'step');
      else link.removeAttribute('aria-current');
    });
    previous.disabled = value === 0;
    next.disabled = value === slides.length - 1;
    const heading = slide.querySelector<HTMLElement>('h2');
    const count = `${value + 1} of ${slides.length}`;
    progress.value = String(value + 1);
    progress.setAttribute('aria-valuetext', `${count}. ${heading?.textContent ?? ''}`);
    position.textContent = count;
    status.textContent = `Slide ${count}. ${heading?.textContent ?? ''}`;
    stage.scrollTop = 0;
    if (focus) heading?.focus({ preventScroll: true });
  }

  function go(value: number, focus = true): void {
    const slide = slides[value];
    if (!slide) return;
    if (value !== index) history.pushState(null, '', `#${slide.id}`);
    display(value, focus);
  }

  function openPanel(name: string): void {
    const panel = panels.find(item => item.dataset.panel === name);
    const slide = slides[index];
    if (!panel || !slide) return;
    panels.forEach(item => { item.hidden = item !== panel; });
    panelTitle.textContent = name === 'overview' ? 'Slide overview'
      : name === 'help' ? 'Using the talk' : `Notes · ${slide.querySelector('h2')?.textContent ?? ''}`;
    if (name === 'notes') notes.textContent = slide.querySelector('[data-note]')?.textContent ?? '';
    dialog.showModal();
    if (name === 'overview') jumps[index]?.focus();
  }

  async function fullscreen(): Promise<void> {
    if (full.disabled) return;
    try {
      if (document.fullscreenElement === root) await document.exitFullscreen();
      else await root.requestFullscreen();
    } catch {
      status.textContent = 'Full screen is unavailable in this window.';
    }
  }

  full.disabled = !document.fullscreenEnabled || typeof root.requestFullscreen !== 'function';
  document.addEventListener('fullscreenchange', () => {
    const active = document.fullscreenElement === root;
    full.setAttribute('aria-pressed', String(active));
    full.textContent = active ? 'Exit full screen' : 'Full screen';
  });

  root.addEventListener('click', event => {
    if (!(event.target instanceof Element)) return;
    const jump = event.target.closest<HTMLAnchorElement>('[data-jump]');
    if (jump) {
      if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
      event.preventDefault();
      go(Number(jump.dataset.jump) - 1);
      return;
    }
    const button = event.target.closest<HTMLButtonElement>('button');
    if (!button) return;
    if (button.dataset.open) openPanel(button.dataset.open);
    switch (button.dataset.action) {
      case 'prev': go(index - 1); break;
      case 'next': go(index + 1); break;
      case 'full': void fullscreen(); break;
      case 'print': window.print(); break;
    }
  });

  progress.addEventListener('input', () => go(progress.valueAsNumber - 1, false));

  document.addEventListener('keydown', event => {
    const target = event.target;
    if (!(target instanceof Element) || dialog.open || event.defaultPrevented || event.isComposing ||
      event.altKey || event.metaKey || event.ctrlKey || target.closest(interactive) ||
      (!root.contains(target) && target !== document.body && target.id !== 'main')) return;
    const key = event.key.toLowerCase();
    if (['o', 'n', 'f', '?'].includes(key) && !root.contains(target)) return;
    switch (key) {
      case 'arrowdown': case 'arrowright': case 'pagedown': go(index + 1); break;
      case 'arrowup': case 'arrowleft': case 'pageup': go(index - 1); break;
      case ' ': go(index + (event.shiftKey ? -1 : 1)); break;
      case 'home': go(0); break;
      case 'end': go(slides.length - 1); break;
      case 'o': openPanel('overview'); break;
      case 'n': openPanel('notes'); break;
      case '?': openPanel('help'); break;
      case 'f': if (!event.repeat) void fullscreen(); break;
      default: return;
    }
    event.preventDefault();
  });

  let start: Touch | null = null;
  stage.addEventListener('touchstart', event => {
    start = event.touches.length === 1 && event.target instanceof Element && !event.target.closest(interactive)
      ? event.touches.item(0) : null;
  }, { passive: true });
  stage.addEventListener('touchcancel', () => { start = null; });
  stage.addEventListener('touchend', event => {
    const origin = start;
    start = null;
    const end = event.changedTouches.item(0);
    if (!origin || !end || origin.identifier !== end.identifier || event.touches.length) return;
    const dx = end.clientX - origin.clientX;
    if (Math.abs(dx) > 55 && Math.abs(dx) > Math.abs(end.clientY - origin.clientY) * 1.6) {
      go(index + (dx < 0 ? 1 : -1));
    }
  }, { passive: true });

  function sync(): void {
    const value = hashIndex();
    if (value !== index) display(value, true);
  }
  window.addEventListener('popstate', sync);
  window.addEventListener('hashchange', sync);
  root.classList.add('talk-ready');
  tools.hidden = false;
  rail.hidden = false;
  display(hashIndex(), /^#\d+$/.test(location.hash));
}

const talk = document.querySelector<HTMLElement>('[data-talk]');
if (talk) startTalk(talk);
export {};
