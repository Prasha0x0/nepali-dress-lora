// Header controls on every page.
import { strings } from '../data/text';

const words = strings.chrome;
const root = document.documentElement;
const media = matchMedia('(prefers-color-scheme: dark)');
const save = (k: string, v: string) => { try { localStorage.setItem(k, v); } catch { /* the choice lasts for this page */ } };
export const say = (t: string) => { const e = document.getElementById('live'); if (e) e.textContent = t; };

const theme = document.getElementById('theme-toggle');
const isDark = () => (root.dataset.theme ? root.dataset.theme === 'dark' : media.matches);
const syncTheme = () => {
  theme?.setAttribute('aria-label', isDark() ? words.use_light : words.use_dark);
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', isDark() ? '#151c24' : '#f7f3ea');
};
theme?.addEventListener('click', () => {
  root.dataset.theme = isDark() ? 'light' : 'dark';
  save('dress-theme', root.dataset.theme);
  syncTheme();
  say(isDark() ? words.dark_on : words.light_on);
});
media.addEventListener('change', syncTheme);
syncTheme();

const still = document.getElementById('still-toggle');
const syncStill = () => {
  const on = 'still' in root.dataset;
  still?.setAttribute('aria-label', on ? words.play_motion : words.pause_motion);
  still?.setAttribute('aria-pressed', String(on));
};
still?.addEventListener('click', () => {
  if ('still' in root.dataset) delete root.dataset.still; else root.dataset.still = '';
  save('dress-still', 'still' in root.dataset ? '1' : '0');
  syncStill();
  dispatchEvent(new Event('dress:still'));
  say('still' in root.dataset ? words.motion_paused : words.motion_plays);
});
syncStill();

const menu = document.getElementById('menu-toggle');
const nav = document.getElementById('site-nav');
const setMenu = (open: boolean) => {
  menu?.setAttribute('aria-expanded', String(open));
  if (open) nav?.setAttribute('data-open', ''); else nav?.removeAttribute('data-open');
};
menu?.addEventListener('click', () => setMenu(menu.getAttribute('aria-expanded') !== 'true'));
nav?.addEventListener('click', (e) => { if ((e.target as Element).closest('a')) setMenu(false); });
addEventListener('keydown', (e) => { if (e.key === 'Escape' && nav?.hasAttribute('data-open')) { setMenu(false); menu?.focus(); } });
