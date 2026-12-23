type Activity = { mount(root: HTMLElement): void };

const loaders: Record<string, () => Promise<Activity>> = {
  'read-the-cloth': () => import('./read-the-cloth'),
  'be-the-judge': () => import('./be-the-judge'),
  'every-prompt': () => import('./every-prompt'),
  'cloth-to-noise': () => import('./cloth-to-noise'),
  'fewer-threads': () => import('./fewer-threads'),
  'say-it-in-nepali': () => import('./say-it-in-nepali'),
};

async function start(root: HTMLElement): Promise<void> {
  const load = loaders[root.id];
  if (!load) return;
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
} else {
  pieces.forEach(piece => void start(piece));
}
