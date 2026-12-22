import { put, strings } from '../data/text';

const words = strings.noise;
type View = 'held' | 'expected';

interface Frame {
  element: HTMLElement;
  image: HTMLImageElement;
  button: HTMLButtonElement;
  held: string;
  heldThumb: string;
  /** The step of the model. Not every step has a saved picture. */
  step: number;
  alt?: string;
  expected?: string;
  expectedThumb?: string;
  sentence: string;
}

function readFrames(plate: HTMLElement): Frame[] {
  const frames: Frame[] = [];
  for (const element of plate.querySelectorAll<HTMLElement>('[data-frame]')) {
    const image = element.querySelector('img');
    const button = element.querySelector('button');
    const { held, heldThumb, expected, expectedThumb, sentence, step, alt } = element.dataset;
    if (!image || !button || !held || !heldThumb || !sentence) return [];
    frames.push({
      element, image, button, held, heldThumb, sentence, step: Number(step),
      ...(alt ? { alt } : {}),
      ...(expected && expectedThumb ? { expected, expectedThumb } : {}),
    });
  }
  return frames;
}

function makeViewer(plate: HTMLElement) {
  const frames = readFrames(plate);
  const main = plate.querySelector<HTMLImageElement>('[data-main]');
  const caption = plate.querySelector<HTMLElement>('[data-caption]');
  const counter = plate.querySelector<HTMLElement>('[data-counter]');
  const range = plate.querySelector<HTMLInputElement>('input[type="range"]');
  const play = plate.querySelector<HTMLButtonElement>('[data-play]');
  const views = plate.querySelectorAll<HTMLButtonElement>('[data-view]');
  if (!main || !caption || !counter || !range || !play || frames.length < 2) return;

  const last = frames.length - 1;
  const total = frames[last]!.step;
  let view: View = 'held';
  let step = 0;
  let timer: number | undefined;
  let active = false;
  const neighbours = new Map<string, HTMLImageElement>();

  function stop() {
    window.clearInterval(timer);
    timer = undefined;
    if (play) play.textContent = words.play;
  }

  function preloadNeighbours() {
    const urls = new Set<string>();
    for (const position of [step - 1, step + 1]) {
      const url = frames[position]?.[view];
      if (url) urls.add(url);
    }
    for (const url of neighbours.keys()) {
      if (!urls.has(url)) neighbours.delete(url);
    }
    for (const url of urls) {
      if (neighbours.has(url)) continue;
      const image = new Image();
      image.decoding = 'async';
      image.src = url;
      neighbours.set(url, image);
    }
  }

  const render = () => {
    const frame = frames[step];
    const url = frame?.[view];
    if (!active || !frame || !url) return;

    if (main.getAttribute('src') !== url) main.src = url;
    const subject = plate.dataset.dress ?? 'garment';
    main.alt = frame.alt ?? put(step === 0 ? words.start_alt : view === 'held' ? words.held_alt : words.expected_alt, { dress: subject, step: frame.step });
    caption.textContent = frame.sentence;
    const time = frame.element.dataset.time;
    counter.textContent = `${frame.step} / ${total}${time ? `, ${put(words.counter_time, { t: time })}` : ''}`;
    range.value = String(step);
    range.setAttribute('aria-valuetext', step === 0 ? words.start_value : put(words.step_value, { step: frame.step, total }));

    frames.forEach((item, position) => {
      item.button.setAttribute('aria-pressed', String(position === step));
      item.element.toggleAttribute('data-current', position === step);
    });
    preloadNeighbours();
  };

  function selectStep(position: number) {
    stop();
    step = position;
    render();
  }

  frames.forEach((frame, position) => {
    frame.button.addEventListener('click', () => selectStep(position));
  });
  range.addEventListener('input', () => selectStep(range.valueAsNumber));

  for (const button of views) {
    button.addEventListener('click', () => {
      const next = button.dataset.view;
      if (next !== 'held' && next !== 'expected') return;
      stop();
      view = next;
      const minimum = view === 'held' ? 0 : 1;
      range.min = String(minimum);
      step = Math.max(step, minimum);
      for (const option of views) {
        option.setAttribute('aria-pressed', String(option === button));
      }
      frames.forEach((frame, position) => {
        const thumb = view === 'expected' ? frame.expectedThumb : frame.heldThumb;
        const src = thumb ?? frame.heldThumb;
        if (frame.image.getAttribute('src') !== src) frame.image.src = src;
        frame.image.alt = '';
        frame.button.disabled = position < minimum;
        frame.button.setAttribute('aria-label', position === 0
          ? (minimum ? words.no_estimate : words.show_start)
          : put(view === 'held' ? words.show_held : words.show_expected, { step: frame.step }));
      });
      render();
    });
  }

  const syncMotion = () => {
    play.disabled = document.documentElement.hasAttribute('data-still');
    if (play.disabled) {
      stop();
      play.textContent = words.off;
    }
  };

  play.addEventListener('click', () => {
    if (timer !== undefined) {
      stop();
      return;
    }
    if (!active || document.documentElement.hasAttribute('data-still')) return;
    if (step === last) {
      step = Number(range.min);
      render();
    }
    play.textContent = words.pause;
    timer = window.setInterval(() => {
      if (document.hidden || document.documentElement.hasAttribute('data-still')) {
        stop();
        syncMotion();
        return;
      }
      step++;
      render();
      if (step >= last) stop();
    }, last < 6 ? 1000 : 700);
  });

  return {
    syncMotion,
    stop,
    setActive(value: boolean) {
      active = value;
      if (active) render();
      else {
        stop();
        neighbours.clear();
      }
      syncMotion();
    },
  };
}

function initNoise() {
  const root = document.querySelector<HTMLElement>('#noise');
  if (!root || root.hasAttribute('data-ready')) return;
  const tabs = Array.from(root.querySelectorAll<HTMLButtonElement>('[role="tab"]'));
  const panels = tabs.map(tab => {
    const panel = document.getElementById(tab.getAttribute('aria-controls') ?? '');
    if (!panel) return;
    const plates = Array.from(panel.querySelectorAll<HTMLElement>('.noise-plate'));
    const viewers = plates.map(makeViewer);
    if (!viewers.length || viewers.some(viewer => !viewer)) return;
    const picks = Array.from(panel.querySelectorAll<HTMLButtonElement>('[data-pick]'));
    return { panel, plates, viewers, picks, tab, chosen: 0 };
  });
  if (!panels.length || panels.some(group => !group)) return;

  // The large pictures load only for the chosen prompt, and only when the visitor is near this part of the page.
  let near = false;
  function show(group: NonNullable<(typeof panels)[number]>, active: boolean) {
    group.viewers.forEach((viewer, index) => {
      const plate = group.plates[index];
      const chosen = !group.picks.length || index === group.chosen;
      if (plate) plate.hidden = !chosen;
      viewer?.setActive(active && near && chosen);
    });
    group.picks.forEach((pick, index) => pick.setAttribute('aria-pressed', String(index === group.chosen)));
  }

  function activate(selected: HTMLButtonElement) {
    for (const group of panels) {
      if (!group) continue;
      const active = group.tab === selected;
      group.tab.tabIndex = active ? 0 : -1;
      group.tab.setAttribute('aria-selected', String(active));
      group.panel.hidden = !active;
      group.panel.setAttribute('role', 'tabpanel');
      group.panel.setAttribute('aria-labelledby', group.tab.id);
      group.panel.tabIndex = 0;
      show(group, active);
    }
  }

  for (const group of panels) {
    group?.picks.forEach((pick, index) => pick.addEventListener('click', () => {
      group.chosen = index;
      show(group, true);
    }));
  }

  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => activate(tab));
    tab.addEventListener('keydown', event => {
      let target: number;
      switch (event.key) {
        case 'ArrowRight': target = (index + 1) % tabs.length; break;
        case 'ArrowLeft': target = (index + tabs.length - 1) % tabs.length; break;
        case 'Home': target = 0; break;
        case 'End': target = tabs.length - 1; break;
        default: return;
      }
      event.preventDefault();
      const next = tabs[target];
      if (next) {
        activate(next);
        next.focus();
      }
    });
  });

  const first = tabs.find(tab => tab.getAttribute('aria-selected') === 'true') ?? tabs[0];
  if (!first) return;
  const viewers = panels.flatMap(group => group?.viewers ?? []);
  const observer = new MutationObserver(() => {
    for (const viewer of viewers) viewer?.syncMotion();
  });
  observer.observe(document.documentElement, {
    attributes: true, attributeFilter: ['data-still'],
  });
  const stopAll = () => {
    for (const viewer of viewers) {
      viewer?.stop();
      viewer?.syncMotion();
    }
  };
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) stopAll();
  });
  window.addEventListener('pagehide', stopAll);
  activate(first);
  root.setAttribute('data-ready', '');
  new IntersectionObserver((entries, watcher) => {
    if (!entries.some(entry => entry.isIntersecting)) return;
    watcher.disconnect();
    near = true;
    for (const group of panels) if (group) show(group, !group.panel.hidden);
  }, { rootMargin: '900px 0px' }).observe(root);
}

initNoise();
