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
  dataset: 'https://huggingface.co/datasets/HFprasha/nepali-traditional-dress',
  /** Set this when the public page exists. The site then shows the link. */
  model: null as string | null,
} as const;
export const nav = [
  { href: '/#haku-patasi', label: strings.nav.dresses },
  { href: '/#noise', label: strings.nav.noise },
  { href: '/paper/', label: strings.nav.paper },
  { href: '/#results', label: strings.nav.results },
  { href: '/#sources', label: strings.nav.sources },
] as const;
