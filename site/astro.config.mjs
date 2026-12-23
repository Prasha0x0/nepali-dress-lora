import { defineConfig } from 'astro/config';

export default defineConfig({
  site: 'https://dress.prashansa.com.np',
  output: 'static',
  trailingSlash: 'always',
  build: { format: 'directory', inlineStylesheets: 'never' },
  devToolbar: { enabled: false },
  vite: {
    // Workers load the same files as the page. With the same names, the build has each file only once.
    worker: { rollupOptions: { output: { assetFileNames: '_astro/[name].[hash][extname]' } } },
    build: { assetsInlineLimit: 0, chunkSizeWarningLimit: 900 },
  },
});
