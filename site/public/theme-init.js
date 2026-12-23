(() => {
  const root = document.documentElement;
  root.classList.add('js');
  let theme = null, motion = null;
  try {
    theme = localStorage.getItem('dress-theme');
    motion = localStorage.getItem('dress-still');
  } catch { /* Follow the system. */ }
  // The visitor's own choice comes first: 1 pauses, 0 plays. Without a choice, the system decides.
  root.toggleAttribute('data-motion', motion === '0');
  root.toggleAttribute('data-still', motion === '1' || (motion !== '0' && matchMedia('(prefers-reduced-motion: reduce)').matches));
  if (theme === 'light' || theme === 'dark') root.dataset.theme = theme;
  const dark = theme === 'dark' || (theme !== 'light' && matchMedia('(prefers-color-scheme: dark)').matches);
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', dark ? '#151c24' : '#f7f3ea');
})();
