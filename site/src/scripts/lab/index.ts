type Activity = { mount(root: HTMLElement): void };

const loaders: Record<string, () => Promise<Activity>> = {
  'read-the-cloth': () => import('./read-the-cloth'),
  'be-the-judge': () => import('./be-the-judge'),
  'every-prompt': () => import('./every-prompt'),
  'cloth-to-noise': () => import('./cloth-to-noise'),
  'fewer-threads': () => import('./fewer-threads'),
  'say-it-in-nepali': () => import('./say-it-in-nepali'),
};

const started = new Set<HTMLElement>();

async function start(root: HTMLElement): Promise<void> {
  const load = loaders[root.id];
  if (!load || started.has(root)) return;
  started.add(root);
  try {
    const activity = await load();
    activity.mount(root);
    root.dataset.ready = '';
  } catch {
    root.removeAttribute('data-ready');
    const message = document.createElement('p');
    message.className = 'lab-note';
    message.textContent = 'The activity could not open. You can still explore the example below.';
    root.querySelector('.lab-piece-head')?.after(message);
  }
}

const pieces = document.querySelectorAll<HTMLElement>('.lab-piece[data-lab]');
if ('IntersectionObserver' in window) {
  const near = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting || !(entry.target instanceof HTMLElement)) continue;
      near.unobserve(entry.target);
      void start(entry.target);
    }
  }, { rootMargin: '400px 0px' });
  pieces.forEach(piece => near.observe(piece));
  // A piece grows when it opens. Open the others one by one while the page is idle, so that nothing moves under a reader.
  const idle = () => new Promise<void>(done => 'requestIdleCallback' in window ? requestIdleCallback(() => done(), { timeout: 1000 }) : setTimeout(done, 200));
  const painted = () => new Promise<void>(done => {
    const late = setTimeout(done, 400);
    requestAnimationFrame(() => requestAnimationFrame(() => { clearTimeout(late); done(); }));
  });
  const rest = async () => {
    let moved = false;
    const mine = () => { moved = true; };
    for (const kind of ['wheel', 'touchstart', 'keydown', 'pointerdown'] as const) addEventListener(kind, mine, { once: true, passive: true });
    for (const piece of pieces) {
      await idle();
      await start(piece);
      // Each piece paints on its own. All pictures in one frame would stop the page.
      await painted();
    }
    // A link to one piece still ends at that piece.
    const target = location.hash && document.getElementById(location.hash.slice(1));
    if (target && !moved) target.scrollIntoView({ behavior: 'instant', block: 'start' });
  };
  if (document.readyState === 'complete') void rest(); else addEventListener('load', () => void rest(), { once: true });
} else {
  pieces.forEach(piece => void start(piece));
}
