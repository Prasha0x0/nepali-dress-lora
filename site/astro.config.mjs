import { defineConfig } from 'astro/config';

export default defineConfig({
  site: 'https://dress.prashansa.com.np',
  output: 'static',
  trailingSlash: 'always',
  build: { format: 'directory', inlineStylesheets: 'never' },
  devToolbar: { enabled: false },
  vite: { build: { assetsInlineLimit: 0, chunkSizeWarningLimit: 900 } },
});
