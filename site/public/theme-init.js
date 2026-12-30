(() => {
  const root = document.documentElement;
  root.classList.add('js');
  let theme = null, motion = null;
  try {
    theme = localStorage.getItem('dress-theme');
    motion = localStorage.getItem('dress-still');
  } catch { /* Follow the system. */ }
  // Everything plays by default, also when the system asks for less motion. The button in the header pauses it, and 1 keeps that choice.
  root.toggleAttribute('data-still', motion === '1');
  if (theme === 'light' || theme === 'dark') root.dataset.theme = theme;
  const dark = theme === 'dark' || (theme !== 'light' && matchMedia('(prefers-color-scheme: dark)').matches);
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', dark ? '#151c24' : '#f7f3ea');
})();
