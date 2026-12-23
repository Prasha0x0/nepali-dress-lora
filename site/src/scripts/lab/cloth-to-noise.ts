function fillGaussian(samples: Float32Array, seed: number): void {
  let state = seed >>> 0;
  function uniform(): number {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return (state + 0.5) / 4294967296;
  }
  for (let i = 0; i < samples.length; i += 2) {
    const radius = Math.sqrt(-2 * Math.log(uniform()));
    const angle = 2 * Math.PI * uniform();
    samples[i] = radius * Math.cos(angle);
    if (i + 1 < samples.length) samples[i + 1] = radius * Math.sin(angle);
  }
}

export function mount(root: HTMLElement): void {
  const controls = root.querySelector<HTMLElement>('[data-controls]')!;
  if (!controls.hidden) return;
  const canvas = root.querySelector<HTMLCanvasElement>('[data-mix]')!;
  const status = root.querySelector<HTMLElement>('[data-message]')!;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    status.textContent = 'The pixel preview is unavailable in this browser.';
    return;
  }
  const poster = root.querySelector<HTMLImageElement>('[data-poster]')!;
  const source = root.querySelector<HTMLSelectElement>('[data-source]')!;
  const fileInput = root.querySelector<HTMLInputElement>('[data-file]')!;
  const drop = root.querySelector<HTMLElement>('[data-drop]')!;
  const level = root.querySelector<HTMLInputElement>('[data-level]')!;
  const marker = root.querySelector<SVGLineElement>('[data-marker]')!;
  const shares = root.querySelector<HTMLElement>('[data-shares]')!;
  const caption = root.querySelector<HTMLElement>('[data-caption]')!;
  const { width, height } = canvas;
  const frame = ctx.createImageData(width, height);
  const noise = new Float32Array(width * height * 3);
  let seed = 413;
  let clean: ImageData | undefined;
  let displayedName = '';
  let displayedSource = source.value;
  let request = 0;
  let pendingFrame = 0;
  fillGaussian(noise, seed);

  function draw(): void {
    pendingFrame = 0;
    const t = level.valueAsNumber;
    const percent = Math.round(100 * t);
    marker.setAttribute('x1', String(percent));
    marker.setAttribute('x2', String(percent));
    shares.textContent = `Portrait (solid) ${100 - percent}% · Noise (dashed) ${percent}%`;
    level.setAttribute('aria-valuetext', `${percent}% noise`);
    if (!clean) return;
    for (let pixel = 0; pixel < width * height; pixel++) {
      for (let channel = 0; channel < 3; channel++) {
        const index = pixel * 4 + channel;
        const x = clean.data[index]! / 127.5 - 1;
        const value = (1 - t) * x + t * noise[pixel * 3 + channel]!;
        // ImageData clamps only the displayed result. The noise samples stay Gaussian.
        frame.data[index] = (value + 1) * 127.5;
      }
      frame.data[pixel * 4 + 3] = 255;
    }
    ctx!.putImageData(frame, 0, 0);
    caption.textContent = `${displayedName} · ${percent}% noise`;
    canvas.setAttribute('aria-label', `${displayedName} mixed with ${percent}% noise`);
    canvas.hidden = false;
    poster.hidden = true;
  }

  async function load(file?: File): Promise<void> {
    const id = ++request;
    const url = file ? '' : source.value;
    const name = file ? 'Your photo' : source.selectedOptions[0]!.text;
    status.textContent = 'Opening the picture…';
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
      displayedName = name;
      displayedSource = url;
      source.value = url;
      status.textContent = file ? 'Your photo is ready.' : `${name} is ready.`;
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
  level.addEventListener('input', schedule);
  root.querySelector('[data-roll]')!.addEventListener('click', () => {
    fillGaussian(noise, ++seed);
    schedule();
    status.textContent = level.valueAsNumber === 0
      ? 'New noise is ready. Move the slider to see it.'
      : 'The portrait now uses a new noise sample.';
  });
  controls.hidden = false;
  void load();
}
