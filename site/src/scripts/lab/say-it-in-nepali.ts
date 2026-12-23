import { buildWordIndex, matchWords } from './word-match.ts';

type Index = ReturnType<typeof buildWordIndex>;
let loading: Promise<Index> | undefined;

function wordIndex(): Promise<Index> {
  loading ??= import('../../data/lab/words.json')
    .then(module => buildWordIndex(module.default))
    .catch((error: unknown) => {
      loading = undefined;
      throw error;
    });
  return loading;
}

export function mount(root: HTMLElement): void {
  const controls = root.querySelector<HTMLElement>('[data-word-controls]')!;
  if (!controls.hidden) return;
  const field = root.querySelector<HTMLTextAreaElement>('[data-request]')!;
  const marked = root.querySelector<HTMLElement>('[data-marked]')!;
  const status = root.querySelector<HTMLElement>('[data-word-status]')!;
  let index: Index | undefined;
  let waiting = false;
  let frame = 0;

  function render(): void {
    frame = 0;
    if (!index) return;
    const text = field.value;
    const matches = matchWords(text, index);
    const sentence = document.createDocumentFragment();
    const add = (tag: string, words: string, className = '') => {
      const element = document.createElement(tag);
      element.className = className;
      element.textContent = words;
      return element;
    };
    const plain = (words: string) => {
      for (const word of words.trim().split(/\s+/)) if (word) sentence.append(add('span', word, 'unknown'));
    };
    let end = 0;
    for (const match of matches) {
      plain(text.slice(end, match.start));
      const term = text.slice(match.start, match.end);
      const known = add('span', '', 'known');
      const word = add('b', term);
      word.lang = /\p{Script=Devanagari}/u.test(term) ? 'ne' : 'ne-Latn';
      const gloss = add('small', match.english.join(', '));
      gloss.lang = 'en';
      known.append(word, gloss);
      sentence.append(known);
      end = match.end;
    }
    plain(text.slice(end));
    marked.removeAttribute('lang');
    marked.replaceChildren(sentence);
    status.textContent = !text.trim() ? 'Write a request to look up its words.'
      : matches.length === 0 ? 'No words from this request appear in the list.'
      : `${matches.length} ${matches.length === 1 ? 'match' : 'matches'} in the word list.`;
  }

  async function update(): Promise<void> {
    if (waiting) return;
    if (!index) {
      waiting = true;
      status.textContent = 'Opening the word list…';
      try {
        index = await wordIndex();
      } catch {
        marked.textContent = field.value;
        status.textContent = 'The word list could not be opened. Edit the request or choose an example to try again.';
        return;
      } finally {
        waiting = false;
      }
    }
    if (!frame) frame = requestAnimationFrame(render);
  }

  controls.addEventListener('focusin', () => void update());
  field.addEventListener('input', () => void update());
  for (const button of controls.querySelectorAll<HTMLButtonElement>('[data-example]')) {
    button.addEventListener('click', () => {
      field.value = button.dataset.example!;
      field.focus();
      void update();
    });
  }
  controls.hidden = false;
}
