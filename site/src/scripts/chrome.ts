// Header controls on every page.
import { strings } from '../data/text';

const words = strings.chrome;
const root = document.documentElement;
const darkScheme = matchMedia('(prefers-color-scheme: dark)');
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const read = (key: string) => { try { return localStorage.getItem(key); } catch { return null; } };
const store = (key: string, value: string | null) => {
  try { if (value === null) localStorage.removeItem(key); else localStorage.setItem(key, value); } catch { /* The choice lasts for this page. */ }
};
export const say = (t: string) => { const e = document.getElementById('live'); if (e) e.textContent = t; };

// Theme: the system's, then the other one, then the same one fixed, then the system's again.
const theme = document.getElementById('theme-toggle');
type Theme = 'light' | 'dark' | 'system';
const system = (): Theme => (darkScheme.matches ? 'dark' : 'light');
const chosen = (): Theme => (root.dataset.theme === 'light' || root.dataset.theme === 'dark' ? root.dataset.theme : 'system');
const nextTheme = (): Theme => {
  const now = chosen();
  if (now === 'system') return system() === 'dark' ? 'light' : 'dark';
  return now === system() ? 'system' : system();
};
const use: Record<Theme, string> = { light: words.use_light, dark: words.use_dark, system: words.use_system };
const on: Record<Theme, string> = { light: words.light_on, dark: words.dark_on, system: words.system_on };
const syncTheme = () => {
  const label = use[nextTheme()];
  theme?.setAttribute('aria-label', label);
  theme?.setAttribute('title', label);
  const dark = (chosen() === 'system' ? system() : chosen()) === 'dark';
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', dark ? '#151c24' : '#f7f3ea');
};
theme?.addEventListener('click', () => {
  const next = nextTheme();
  if (next === 'system') delete root.dataset.theme; else root.dataset.theme = next;
  store('dress-theme', next === 'system' ? null : next);
  syncTheme();
  say(on[next]);
});
darkScheme.addEventListener('change', syncTheme);
syncTheme();

// Motion: '1' pauses everything, '0' plays, and without a choice the system decides, also while the page is open.
const still = document.getElementById('still-toggle');
let motion = read('dress-still');
const syncStill = () => {
  const paused = motion === '1' || (motion !== '0' && reduced.matches);
  const label = paused ? words.play_motion : words.pause_motion;
  root.toggleAttribute('data-motion', motion === '0');
  root.toggleAttribute('data-still', paused);
  still?.setAttribute('aria-label', label);
  still?.setAttribute('title', label);
  return paused;
};
still?.addEventListener('click', () => {
  motion = root.hasAttribute('data-still') ? (reduced.matches ? '0' : null) : '1';
  store('dress-still', motion);
  const paused = syncStill();
  dispatchEvent(new Event('dress:still'));
  say(paused ? words.motion_paused : words.motion_plays);
});
reduced.addEventListener('change', () => { syncStill(); dispatchEvent(new Event('dress:still')); });
syncStill();

// A page that comes back from the browser's memory can be older than the last choice on another page.
addEventListener('pageshow', (e) => {
  if (!e.persisted) return;
  const saved = read('dress-theme');
  if (saved === 'light' || saved === 'dark') root.dataset.theme = saved; else delete root.dataset.theme;
  syncTheme();
  motion = read('dress-still');
  syncStill();
  dispatchEvent(new Event('dress:still'));
});

const menu = document.getElementById('menu-toggle');
const nav = document.getElementById('site-nav');
const setMenu = (open: boolean) => {
  menu?.setAttribute('aria-expanded', String(open));
  nav?.toggleAttribute('data-open', open);
};
menu?.addEventListener('click', () => setMenu(menu.getAttribute('aria-expanded') !== 'true'));
document.addEventListener('click', (e) => {
  const at = e.target as Element;
  if (nav?.hasAttribute('data-open') && !menu?.contains(at) && (!nav.contains(at) || at.closest('a'))) setMenu(false);
});
matchMedia('(min-width: 900px)').addEventListener('change', () => setMenu(false));
addEventListener('keydown', (e) => { if (e.key === 'Escape' && nav?.hasAttribute('data-open')) { setMenu(false); menu?.focus(); } });
