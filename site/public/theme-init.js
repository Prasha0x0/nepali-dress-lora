(() => {
  const root = document.documentElement;
  root.classList.add('js');
  let choice = null;
  try {
    choice = localStorage.getItem('dress-theme');
    if (localStorage.getItem('dress-still') === '1') root.dataset.still = '';
  } catch {}
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) root.dataset.still = '';
  if (choice === 'light' || choice === 'dark') root.dataset.theme = choice;
  const dark = choice === 'dark' || (choice !== 'light' && matchMedia('(prefers-color-scheme: dark)').matches);
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', dark ? '#151c24' : '#f7f3ea');
})();
