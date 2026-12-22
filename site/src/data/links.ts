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
  /** Set these when the public pages exist. The site then shows the links. */
  dataset: null as string | null,
  model: null as string | null,
} as const;
export const nav = [
  { href: '/#haku-patasi', label: 'The dresses' },
  { href: '/#noise', label: 'Noise to cloth' },
  { href: '/paper/', label: 'The paper' },
  { href: '/#results', label: 'Results' },
  { href: '/#sources', label: 'Sources' },
] as const;
