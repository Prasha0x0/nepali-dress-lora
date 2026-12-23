import { paper } from './results';

/** The one BibTeX entry of the paper, for the paper page and the about page. */
export const bibtex = `@misc{tuladhar${paper.month.slice(0, 4)}dress,
  author = {Tuladhar, Prashansa},
  title = {${paper.title}},
  year = {${paper.month.slice(0, 4)}},
  month = dec,
  url = {${paper.repo}}
}`;
