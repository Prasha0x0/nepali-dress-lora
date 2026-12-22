import { put, strings } from '../data/text';

function mountGallery(root: HTMLElement): void {
  const dialog = root.querySelector<HTMLDialogElement>('dialog');
  const links = Array.from(root.querySelectorAll<HTMLAnchorElement>('[data-print-link]'));
  const imageSlot = dialog?.querySelector<HTMLElement>('[data-print-image]');
  const caption = dialog?.querySelector<HTMLElement>('[data-print-caption]');
  const position = dialog?.querySelector<HTMLElement>('[data-print-position]');
  const previous = dialog?.querySelector<HTMLButtonElement>('[data-print-prev]');
  const next = dialog?.querySelector<HTMLButtonElement>('[data-print-next]');
  const close = dialog?.querySelector<HTMLButtonElement>('[data-print-close]');

  if (!dialog || typeof dialog.showModal !== 'function' || !links.length ||
      !imageSlot || !caption || !position || !previous || !next || !close) return;

  let current = 0;
  let opener: HTMLAnchorElement | undefined;

  function display(index: number): boolean {
    const link = links[index];
    const figure = link?.closest('figure');
    const label = figure?.querySelector('figcaption');
    const thumbnail = link?.querySelector('img');
    if (!link || !label || !thumbnail || !imageSlot || !caption || !position) return false;

    const image = new Image();
    image.alt = thumbnail.alt;
    image.width = thumbnail.width;
    image.height = thumbnail.height;
    image.src = link.href;
    imageSlot.replaceChildren(image);

    const details = document.createElement('div');
    details.className = 'print-label';
    for (const child of label.children) details.append(child.cloneNode(true));
    caption.replaceChildren(details);
    current = index;
    const subject = label.querySelector('.print-subject')?.textContent?.trim() ?? '';
    position.textContent = `${index + 1} of ${links.length}`;
    position.setAttribute('aria-label', put(strings.gallery.position, { n: index + 1, total: links.length, subject }));
    return true;
  }

  function advance(step: number): void {
    display((current + step + links.length) % links.length);
    dialog?.scrollTo(0, 0);
  }

  links.forEach((link, index) => {
    link.addEventListener('click', event => {
      if (event.defaultPrevented || event.button !== 0 || event.ctrlKey ||
          event.metaKey || event.shiftKey || event.altKey) return;
      if (!display(index)) return;
      dialog.showModal();
      opener = link;
      event.preventDefault();
    });
  });

  previous.addEventListener('click', () => advance(-1));
  next.addEventListener('click', () => advance(1));
  close.addEventListener('click', () => dialog.close());
  dialog.addEventListener('keydown', event => {
    if (event.altKey || event.metaKey || event.ctrlKey || event.shiftKey) return;
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault();
      advance(event.key === 'ArrowLeft' ? -1 : 1);
    }
  });
  // Escape uses the native cancel action, which also fires close.
  dialog.addEventListener('close', () => {
    opener?.focus({ preventScroll: true });
    opener = undefined;
  });
}

document.querySelectorAll<HTMLElement>('[data-print-gallery]').forEach(mountGallery);
