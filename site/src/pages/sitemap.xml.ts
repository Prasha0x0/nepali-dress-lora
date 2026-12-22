import type { APIRoute } from 'astro';
import { SITE } from '../data/links';

export const prerender = true;

export const GET: APIRoute = () => {
  const entries = ['/', '/paper/'].map(path =>
    `  <url><loc>${new URL(path, SITE).href}</loc></url>`
  );

  return new Response([
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
    ...entries,
    '</urlset>',
    '',
  ].join('\n'), {
    headers: { 'Content-Type': 'application/xml; charset=utf-8' },
  });
};
