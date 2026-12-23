import strings from './strings.json';

export const SITE = 'https://dress.prashansa.com.np';
export const links = {
  author: 'https://prashansa.com.np',
  repo: 'https://github.com/Prasha0x0/nepali-dress-lora',
  issues: 'https://github.com/Prasha0x0/nepali-dress-lora/issues',
  colab: 'https://colab.research.google.com/github/Prasha0x0/nepali-dress-lora/blob/main/nepali_dress_lora.ipynb',
  weights: 'https://github.com/Prasha0x0/nepali-dress-lora/tree/main/results/finetuned_lora_v2',
  results: 'https://github.com/Prasha0x0/nepali-dress-lora/tree/main/results',
  kaggle: 'https://www.kaggle.com/datasets/bimarshakhanal/nepali-cultural-dress-and-ornaments',
  pdf: '/paper/nepali-dress-paper.pdf',
  talkPdf: '/talk/nepali-dress-talk.pdf',
  dataset: 'https://huggingface.co/datasets/HFprasha/nepali-traditional-dress',
  translator: 'https://huggingface.co/HFprasha/nepali-prompt-translator',
  /** Set this when the public page exists. The site then shows the link. */
  model: null as string | null,
} as const;
export const nav = [
  { href: '/', label: strings.nav.dresses },
  { href: '/talk/', label: strings.nav.talk },
  { href: '/paper/', label: strings.nav.paper },
  { href: '/lab/', label: strings.nav.lab },
  { href: '/about/', label: strings.nav.about },
  { href: links.repo, label: strings.nav.github },
  { href: links.colab, label: strings.nav.colab },
] as const;
/** The pages of the site, for the sitemap. */
export const pages = nav.map((n) => n.href).filter((href) => href.startsWith('/'));
