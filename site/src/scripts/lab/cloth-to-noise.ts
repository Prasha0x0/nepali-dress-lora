import { fillGaussian, mix } from './noise-mix';

export function mount(root: HTMLElement): void {
  const find = <T extends HTMLElement>(selector: string) => root.querySelector<T>(selector)!;
  const controls = find('[data-controls]');
  if (!controls.hidden) return;
  const canvas = find<HTMLCanvasElement>('[data-mix]');
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('No 2D canvas');
  const status = find('[data-message]');
  const source = find<HTMLSelectElement>('[data-source]');
  const fileInput = find<HTMLInputElement>('[data-file]');
  const drop = find('[data-drop]');
  const level = find<HTMLInputElement>('[data-level]');
  const play = find<HTMLButtonElement>('[data-play]');
  const caption = find('[data-caption]');
  const small = { clean: find<HTMLCanvasElement>('[data-clean]'), noise: find<HTMLCanvasElement>('[data-noise]') };
  const { width, height } = canvas;
  const frame = ctx.createImageData(width, height);
  const noise = new Float32Array(width * height * 3);
  let seed = 413;
  let clean: ImageData | undefined;
  let displayedName = '';
  let displayedSource = source.value;
  let request = 0;
  let pendingFrame = 0;
  let playing = 0;

  /** Copies the large canvas into one of the two small pictures. */
  function thumb(target: HTMLCanvasElement): void {
    target.getContext('2d')?.drawImage(canvas, 0, 0, target.width, target.height);
  }

  function showNoise(): void {
    if (!clean) return;
    mix(frame.data, clean.data, noise, 1);
    ctx!.putImageData(frame, 0, 0);
    thumb(small.noise);
  }

  function draw(): void {
    pendingFrame = 0;
    const t = level.valueAsNumber;
    const percent = Math.round(100 * t);
    level.setAttribute('aria-valuetext', `${percent}% noise`);
    find('[data-clean-share]').textContent = `${100 - percent}%`;
    find('[data-noise-share]').textContent = `${percent}%`;
    if (!clean) return;
    mix(frame.data, clean.data, noise, t);
    ctx!.putImageData(frame, 0, 0);
    caption.textContent = `${displayedName} · ${percent}% noise`;
    canvas.setAttribute('aria-label', `${displayedName} mixed with ${percent}% noise`);
  }

  async function load(file?: File): Promise<void> {
    const id = ++request;
    const url = file ? '' : source.value;
    const name = file ? 'Your photo' : source.selectedOptions[0]!.text;
    if (file) status.textContent = 'Opening the picture…';
    let objectUrl: string | undefined;
    let bitmap: ImageBitmap | undefined;
    try {
      let image: ImageBitmap | HTMLImageElement;
      if (file && typeof createImageBitmap === 'function') {
        bitmap = await createImageBitmap(file);
        image = bitmap;
      } else {
        const element = new Image();
        if (file) objectUrl = URL.createObjectURL(file);
        element.src = objectUrl ?? url;
        await element.decode();
        image = element;
      }
      if (id !== request) return;
      const w = image instanceof HTMLImageElement ? image.naturalWidth : image.width;
      const h = image instanceof HTMLImageElement ? image.naturalHeight : image.height;
      const scale = Math.max(width / w, height / h);
      const cropW = width / scale;
      const cropH = height / scale;
      ctx!.fillStyle = '#ffffff';
      ctx!.fillRect(0, 0, width, height);
      ctx!.drawImage(image, (w - cropW) / 2, (h - cropH) / 2, cropW, cropH, 0, 0, width, height);
      clean = ctx!.getImageData(0, 0, width, height);
      thumb(small.clean);
      showNoise();
      displayedName = name;
      displayedSource = url;
      source.value = url;
      status.textContent = file ? 'Your photo is ready.' : '';
      if (pendingFrame) cancelAnimationFrame(pendingFrame);
      draw();
    } catch {
      if (id === request) {
        source.value = displayedSource;
        status.textContent = 'This picture could not be opened. Choose another portrait or photo.';
      }
    } finally {
      bitmap?.close();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    }
  }

  function accept(file?: File): void {
    if (!file) return;
    if (file.type && !file.type.startsWith('image/')) {
      status.textContent = 'Choose an image file for the preview.';
      return;
    }
    void load(file);
  }
  function schedule(): void {
    if (!pendingFrame) pendingFrame = requestAnimationFrame(draw);
  }
  function stop(): void {
    cancelAnimationFrame(playing);
    playing = 0;
    play.textContent = 'Play';
    play.setAttribute('aria-pressed', 'false');
  }

  // Play takes five seconds from the picture to the noise. From full noise it goes back.
  play.addEventListener('click', () => {
    if (playing) { stop(); return; }
    const from = level.valueAsNumber;
    const to = from > .98 ? 0 : 1;
    const time = 5000 * Math.abs(to - from);
    let start = 0;
    play.textContent = 'Pause';
    play.setAttribute('aria-pressed', 'true');
    const tick = (now: number) => {
      start ||= now;
      const share = Math.min(1, (now - start) / time);
      level.valueAsNumber = from + (to - from) * share;
      draw();
      if (share < 1) playing = requestAnimationFrame(tick); else stop();
    };
    playing = requestAnimationFrame(tick);
  });
  source.addEventListener('change', () => void load());
  fileInput.addEventListener('change', () => {
    accept(fileInput.files?.[0]);
    fileInput.value = '';
  });
  drop.addEventListener('dragover', (event) => {
    event.preventDefault();
    drop.dataset.dragging = '';
  });
  drop.addEventListener('dragleave', () => delete drop.dataset.dragging);
  drop.addEventListener('drop', (event) => {
    event.preventDefault();
    delete drop.dataset.dragging;
    accept(event.dataTransfer?.files[0]);
  });
  level.addEventListener('input', () => { if (playing) stop(); schedule(); });
  find('[data-roll]').addEventListener('click', () => {
    fillGaussian(noise, ++seed);
    showNoise();
    draw();
    status.textContent = level.valueAsNumber === 0
      ? 'New noise is ready. Move the slider to see it.'
      : 'The portrait now uses a new noise sample.';
  });
  fillGaussian(noise, seed);
  controls.hidden = false;
  void load();
}
