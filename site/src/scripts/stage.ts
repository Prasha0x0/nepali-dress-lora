import { strings } from '../data/text';
import { dresses, type DressId } from '../data/dresses';
import type { World, HotspotView } from '../scene/world';

interface StageBinding {
  ready(): void;
  points(): void;
  still(on: boolean): void;
  disconnect(): void;
  live(value: boolean): void;
  tour(q: number): void;
  open(q: number): void;
  leave(): void;
  position(spots: readonly HotspotView[]): void;
  measure(): void;
}

/** The panel opens when the dress is complete, and folds to its name before the woven band comes. */
const OPEN_FROM: Record<DressId, number> = { 'haku-patasi': 0.05, 'gunyu-cholo': 0.42, bakkhu: 0.42 };
const OPEN_TO = 0.965;
/** After this part of the scroll with the whole figure, the tour of details starts. It ends with the whole figure. */
const WHOLE = 0.12;
const TOUR_TO = 0.9;

function attachStage(world: World, id: DressId, root: HTMLElement, signal: AbortSignal): StageBinding {
  function element<T extends HTMLElement>(selector: string): T {
    const found = root.querySelector<T>(selector);
    if (!found) throw new Error(`Missing ${selector} in the ${id} stage`);
    return found;
  }

  const view = element<HTMLElement>('[data-stage]');
  const layer = element<HTMLElement>('[data-spots]');
  const detail = element<HTMLElement>('.stage-detail');
  const pull = element<HTMLInputElement>('[data-pull]');
  const isolate = element<HTMLButtonElement>('[data-action="isolate"]');
  const replay = root.querySelector<HTMLButtonElement>('[data-action="replay"]');
  const about = element<HTMLDetailsElement>('.stage-about');
  const scroller = element<HTMLElement>('.stage-scroll');
  // The arrow at the lower edge goes away when all text was read.
  const more = () => scroller.toggleAttribute('data-more', scroller.scrollTop + scroller.clientHeight < scroller.scrollHeight - 12);
  scroller.addEventListener('scroll', more, { passive: true, signal });
  const edge = new ResizeObserver(more);
  edge.observe(scroller);
  for (const group of scroller.querySelectorAll('details')) group.addEventListener('toggle', more, { signal });
  // On a phone the buttons are one row. A name that is cut at the left edge fades out, as at the right edge.
  for (const row of scroller.querySelectorAll<HTMLElement>('.stage-chips')) row.addEventListener('scroll', () => row.toggleAttribute('data-scrolled', row.scrollLeft > 4), { passive: true, signal });
  const chips = Array.from(root.querySelectorAll<HTMLButtonElement>('button[data-part]'));
  const controls = Array.from(root.querySelectorAll<HTMLButtonElement | HTMLInputElement>('button, input'));
  const pins = new Map<string, HTMLButtonElement>();
  const labels = new Map<string, HTMLElement>();
  for (const button of chips) {
    if (button.classList.contains('spot') && button.dataset.part) pins.set(button.dataset.part, button);
  }
  for (const entry of root.querySelectorAll<HTMLElement>('[data-entry]')) {
    if (entry.dataset.entry) labels.set(entry.dataset.entry, entry);
  }

  const desktop = matchMedia('(min-width: 900px), (min-width: 640px) and (max-height: 520px)');
  function setAboutLayout(): void {
    about.open = desktop.matches;
  }
  setAboutLayout();
  desktop.addEventListener('change', setAboutLayout, { signal });

  let ready = false;
  let pointed = false;
  let calm = false;
  let live = false;
  let opened = false;
  let selected: string | null = null;
  let isolated = false;
  let rect = view.getBoundingClientRect();
  let inertia = 0;

  function stopInertia(): void {
    cancelAnimationFrame(inertia);
    inertia = 0;
  }

  // After the dress is complete, the scroll shows three details. The first action of the visitor ends this tour.
  const stops: readonly string[] = dresses[id].tour.filter((part) => labels.has(part));
  let guided = true;
  let stop = -1;
  function tour(q: number): void {
    if (!guided || !live || !stops.length) return;
    const from = OPEN_FROM[id] + WHOLE;
    const next = q < from || q > TOUR_TO ? -1 : Math.min(stops.length - 1, Math.floor(((q - from) / (TOUR_TO - from)) * stops.length));
    if (next === stop) return;
    stop = next;
    select(next < 0 ? null : stops[next] ?? null);
  }
  function lead(): void {
    guided = false;
  }
  root.addEventListener('pointerdown', lead, { signal });
  root.addEventListener('keydown', lead, { signal });

  /** The button of a part in the panel. Its pin on the figure can go away, the button stays. */
  const buttonOf = (part: string | null | undefined) => chips.find((c) => c.dataset.part === part && !c.classList.contains('spot'));

  /** A pin with the focus goes away: the focus moves to the button of the same part. */
  function rescue(pin: Element | null): void {
    if (!(pin instanceof HTMLElement) || !layer.contains(pin)) return;
    const button = buttonOf(pin.dataset.part), group = button?.closest('details');
    if (group) group.open = true;
    button?.focus({ preventScroll: true });
    if (document.activeElement !== button) view.focus({ preventScroll: true });
  }

  function select(part: string | null): void {
    const entry = part === null ? undefined : labels.get(part);
    selected = entry ? part : null;
    stopInertia();
    world.focus(id, selected);
    if (!selected) isolated = false;
    world.dress(id)?.isolate(isolated);
    isolate.disabled = !selected;
    isolate.setAttribute('aria-pressed', String(isolated));
    for (const chip of chips) chip.setAttribute('aria-pressed', String(chip.dataset.part === selected));

    if (entry) {
      const list = document.createElement('dl');
      for (const child of entry.children) list.append(child.cloneNode(true));
      detail.replaceChildren(list);
      const chip = buttonOf(selected);
      const group = chip?.closest<HTMLDetailsElement>('details');
      if (chip && group) {
        group.open = true;
        const box = scroller.getBoundingClientRect(), at = chip.getBoundingClientRect();
        // The name of the group stays above its buttons if there is room, so no row is cut at an edge.
        const head = box.height > 128 ? 44 : 6;
        if (at.top < box.top + head - 4 || at.bottom > box.bottom - 36) scroller.scrollTop += at.top - box.top - head;
        const row = chip.parentElement!;
        row.scrollLeft += at.left - row.getBoundingClientRect().left - 48;
      }
    } else {
      const prompt = document.createElement('p');
      prompt.className = 'small';
      prompt.textContent = strings.stage.choose;
      detail.replaceChildren(prompt);
    }
  }

  root.addEventListener('click', (event) => {
    const button = event.target instanceof Element ? event.target.closest('button') : null;
    if (!ready || !button || button.disabled) return;
    // A screen reader can send only the click.
    lead();
    stopInertia();
    if (button.dataset.part) {
      // The keyboard can reach a part before the points are cloth. Then the dress is complete at once.
      if (!live) world.form(id, 1);
      select(button.dataset.part);
      return;
    }
    switch (button.dataset.action) {
      case 'isolate':
        isolated = !isolated;
        world.dress(id)?.isolate(isolated);
        isolate.setAttribute('aria-pressed', String(isolated));
        world.wake();
        break;
      case 'reset':
        select(null);
        pull.value = '0';
        world.form(id, null);
        world.reset(id);
        break;
      case 'replay':
        select(null);
        pull.value = '0';
        world.reset(id);
        world.replay(id);
        break;
      case 'left': world.turn(id, -Math.PI / 12); break;
      case 'right': world.turn(id, Math.PI / 12); break;
      case 'in': world.zoom(id, 1.2); break;
      case 'out': world.zoom(id, 1 / 1.2); break;
    }
  }, { signal });

  pull.addEventListener('input', () => {
    if (!ready) return;
    world.dress(id)?.pull(pull.valueAsNumber);
    world.wake();
  }, { signal });

  root.addEventListener('keydown', (event) => {
    if (!ready) return;
    if (event.key === 'Escape') {
      select(null);
      event.preventDefault();
      return;
    }
    if (event.target !== view) return;
    stopInertia();
    switch (event.key) {
      case 'ArrowLeft': world.turn(id, -0.14); break;
      case 'ArrowRight': world.turn(id, 0.14); break;
      case 'ArrowUp': world.turn(id, 0, 0.07); break;
      case 'ArrowDown': world.turn(id, 0, -0.07); break;
      case '+': case '=': world.zoom(id, 1.15); break;
      case '-': case '_': world.zoom(id, 1 / 1.15); break;
      default: return;
    }
    event.preventDefault();
  }, { signal });

  layer.addEventListener('pointerover', (event) => { world.hold = event.target instanceof Element && !!event.target.closest('.spot'); }, { signal });
  layer.addEventListener('pointerout', () => { world.hold = false; }, { signal });

  view.addEventListener('wheel', (event) => {
    if (!ready || !event.ctrlKey || !event.cancelable) return;
    event.preventDefault();
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? rect.height : 1;
    const delta = Math.max(-160, Math.min(160, event.deltaY * unit));
    world.zoom(id, Math.exp(-delta * 0.007));
  }, { passive: false, signal });

  interface Contact {
    x: number;
    y: number;
    startX: number;
    startY: number;
  }

  const contacts = new Map<number, Contact>();
  let moved = false;
  let pinched = false;
  let lastMove = 0;
  let speed = 0;

  function separation(): number {
    const [a, b] = contacts.values();
    return a && b ? Math.hypot(a.x - b.x, a.y - b.y) : 0;
  }

  view.addEventListener('pointerdown', (event) => {
    if (!ready || event.button !== 0 || contacts.size >= 2) return;
    if (event.target instanceof Element && event.target.closest('button')) return;
    stopInertia();
    if (!contacts.size) {
      moved = false;
      pinched = false;
      speed = 0;
      lastMove = performance.now();
    } else {
      pinched = true;
    }
    contacts.set(event.pointerId, {
      x: event.clientX, y: event.clientY, startX: event.clientX, startY: event.clientY,
    });
    view.setPointerCapture(event.pointerId);
  }, { signal });

  view.addEventListener('pointermove', (event) => {
    const contact = contacts.get(event.pointerId);
    if (!contact) return;
    const distance = separation();
    let dx = event.clientX - contact.x;
    let dy = event.clientY - contact.y;
    contact.x = event.clientX;
    contact.y = event.clientY;
    if (pinched) {
      const next = separation();
      if (distance > 2 && next > 2) world.zoom(id, next / distance);
      return;
    }
    if (!moved) {
      dx = contact.x - contact.startX;
      dy = contact.y - contact.startY;
      if (Math.hypot(dx, dy) < 5) return;
      moved = true;
    }
    const now = performance.now();
    const yaw = dx * 0.0075;
    speed = Math.max(-0.009, Math.min(0.009, yaw / Math.max(8, now - lastMove)));
    lastMove = now;
    world.turn(id, yaw, event.pointerType === 'mouse' ? dy * 0.0075 : 0);
  }, { signal });

  function flick(): void {
    let previous = performance.now();
    function step(now: number): void {
      if (!live || world.still || document.documentElement.hasAttribute('data-still')) return;
      const dt = Math.min(40, now - previous);
      previous = now;
      speed *= Math.exp(-dt / 85);
      if (Math.abs(speed) < 0.00012) return;
      world.turn(id, speed * dt);
      inertia = requestAnimationFrame(step);
    }
    inertia = requestAnimationFrame(step);
  }

  view.addEventListener('pointerup', (event) => {
    const contact = contacts.get(event.pointerId);
    if (!contact) return;
    contacts.delete(event.pointerId);
    if (pinched) return;
    if (!moved && Math.hypot(event.clientX - contact.startX, event.clientY - contact.startY) < 5) {
      if (live) select(world.pick(id, event.clientX, event.clientY));
    } else if (performance.now() - lastMove < 75) {
      flick();
    }
  }, { signal });

  function cancel(event: PointerEvent): void {
    if (contacts.delete(event.pointerId)) {
      pinched = true;
      stopInertia();
    }
  }
  view.addEventListener('pointercancel', cancel, { signal });
  view.addEventListener('lostpointercapture', cancel, { signal });

  function setReplay(): void {
    if (replay) replay.disabled = !ready || !pointed || calm;
  }

  return {
    tour,
    open(q) {
      const next = ready && q < OPEN_TO && (world.still || q >= OPEN_FROM[id]);
      if (opened === next) return;
      opened = next;
      root.toggleAttribute('data-open', opened);
      if (opened) return;
      // The place changes with the whole figure in view.
      stop = -1;
      if (selected) select(null);
    },
    leave() {
      if (ready) world.form(id, null);
    },
    measure() {
      rect = view.getBoundingClientRect();
    },
    ready() {
      if (ready) return;
      ready = true;
      for (const control of controls) control.disabled = false;
      isolate.disabled = !selected;
      setReplay();
      root.toggleAttribute('data-ready', true);
    },
    points() {
      pointed = true;
      setReplay();
    },
    still(on) {
      calm = on;
      setReplay();
    },
    disconnect() {
      stopInertia();
      edge.disconnect();
      if (selected) {
        const prompt = document.createElement('p');
        prompt.className = 'small';
        prompt.textContent = strings.stage.choose;
        detail.replaceChildren(prompt);
      }
      for (const chip of chips) chip.setAttribute('aria-pressed', 'false');
      for (const control of controls) control.disabled = true;
      pull.value = '0';
      layer.hidden = layer.inert = true;
      about.open = true;
      for (const name of ['data-ready', 'data-live', 'data-open', 'data-more']) root.removeAttribute(name);
    },
    live(value) {
      const next = value && ready;
      if (live === next) return;
      live = next;
      root.toggleAttribute('data-live', live);
      if (!live) rescue(document.activeElement);
      layer.inert = !live;
      layer.hidden = !live;
      for (const pin of pins.values()) pin.tabIndex = live ? 0 : -1;
      if (!live) {
        stopInertia();
        contacts.clear();
      }
    },
    position(spots) {
      if (!live) return;
      // Pins that would cover each other wait until the visitor comes closer. The selected pin always shows.
      const taken: [number, number][] = [];
      const order = selected ? [...spots].sort((a, b) => Number(b.id === selected) - Number(a.id === selected)) : spots;
      for (const spot of order) {
        const pin = pins.get(spot.id);
        if (!pin) continue;
        const x = spot.x - rect.left;
        const y = spot.y - rect.top;
        const visible = spot.front && x >= 0 && x <= rect.width && y >= 0 && y <= rect.height
          && taken.every(([tx, ty]) => Math.hypot(tx - x, ty - y) > 30);
        if (pin.hidden === visible) {
          if (!visible && pin === document.activeElement) rescue(pin);
          pin.hidden = !visible;
        }
        if (!visible) continue;
        taken.push([x, y]);
        pin.style.setProperty('transform', `translate3d(${x - 22}px, ${y - 22}px, 0)`);
        pin.toggleAttribute('data-label-left', x > rect.width / 2);
      }
    },
  };
}

export function connectStages(world: World, signal: AbortSignal): {
  frame(dress: DressId, spots: readonly HotspotView[], form: number, live: boolean, q: number): void;
  ready(dress: DressId): void;
  points(dress: DressId): void;
  still(on: boolean): void;
  disconnect(): void;
} {
  const stages = new Map<DressId, StageBinding>();
  const measure = () => {
    for (const stage of stages.values()) stage.measure();
  };
  const observer = new ResizeObserver(measure);
  observer.observe(document.body);
  for (const id of Object.keys(dresses) as DressId[]) {
    const root = document.querySelector<HTMLElement>(`.stage[data-dress="${id}"]`);
    if (!root) continue;
    stages.set(id, attachStage(world, id, root, signal));
    observer.observe(root);
  }
  measure();
  window.addEventListener('resize', measure, { signal });
  window.addEventListener('scroll', measure, { passive: true, signal });

  let previous: DressId | undefined;
  return {
    ready(dress) {
      stages.get(dress)?.ready();
    },
    points(dress) {
      stages.get(dress)?.points();
    },
    still(on) {
      for (const stage of stages.values()) stage.still(on);
    },
    disconnect() {
      observer.disconnect();
      for (const stage of stages.values()) stage.disconnect();
    },
    frame(dress, spots, _form, live, q) {
      if (previous && previous !== dress) { stages.get(previous)?.live(false); stages.get(previous)?.leave(); }
      previous = dress;
      const stage = stages.get(dress);
      stage?.live(live);
      stage?.open(q);
      if (live) { stage?.position(spots); stage?.tour(q); }
    },
  };
}
