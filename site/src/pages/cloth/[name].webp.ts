// Pictures of the woven pattern for pages without scripts and for the talk: the same mathematics as piece 5 of the lab.
import type { APIRoute, GetStaticPaths } from 'astro';
import sharp from 'sharp';
import { motifColour, rebuild, stripColour, weave } from '../../scripts/lab/cloth-draw';
import { clothSize, makeMotif, motifSize, truncatedSvd, type Term } from '../../scripts/lab/svd';
import { fillGaussian, mix } from '../../scripts/lab/noise-mix';
import { training } from '../../data/results';

export const prerender = true;
const rank = training.unetRank;
const ranks = [1, 4, rank, 16];
export const getStaticPaths: GetStaticPaths = () =>
  [...ranks.map(r => `rank-${r}`), 'down', 'across', 'original', 'mix-25', 'mix-50', 'mix-75'].map(name => ({ params: { name } }));

const terms: Term[][] = makeMotif('weave').map(channel => {
  const job = truncatedSvd(channel, motifSize, motifSize, 16);
  let step = job.next();
  while (!step.done) step = job.next();
  return step.value;
});

const whole = Float32Array.from(makeMotif('weave').flatMap(channel => Array.from(channel)));

async function webp(data: Uint8ClampedArray, width: number, height: number): Promise<Response> {
  const picture = await sharp(data, { raw: { width, height, channels: 4 } }).webp({ quality: 80 }).toBuffer();
  return new Response(new Uint8Array(picture), { headers: { 'Content-Type': 'image/webp' } });
}

/** A gallery portrait with a share of noise, as piece 4 mixes it. */
async function mixture(t: number): Promise<Response> {
  const width = 240, height = 360;
  const clean = await sharp('src/assets/gallery/gunyu_en_04_klein.jpg').resize(width, height).ensureAlpha().raw().toBuffer();
  const noise = new Float32Array(width * height * 3);
  fillGaussian(noise, 413);
  const data = new Uint8ClampedArray(clean.length);
  mix(data, clean, noise, t);
  return webp(data, width, height);
}

export const GET: APIRoute = async ({ params }) => {
  const name = params.name!;
  if (name.startsWith('mix-')) return mixture(Number(name.slice(4)) / 100);
  const cell = 8;
  const strip = name === 'down' || name === 'across';
  // Two crossings for each thread of a strip, and one empty crossing between threads.
  const cols = name === 'down' ? rank * 3 : clothSize;
  const rows = name === 'across' ? rank * 3 : clothSize;
  const data = new Uint8ClampedArray(cols * rows * cell * cell * 4);
  if (strip) {
    const threads = Array.from({ length: rank }, (_, k) => stripColour('weave', terms, k, name));
    weave(data, cols, rows, cell, (col, row, channel) => {
      const [across, along] = name === 'down' ? [col, row] : [row, col];
      return across % 3 === 2 ? 0 : threads[Math.floor(across / 3)]!(along, channel);
    });
    for (let i = 0; i < data.length; i += 4) {
      const x = i / 4 % (cols * cell), y = Math.floor(i / 4 / (cols * cell));
      if (Math.floor((name === 'down' ? x : y) / cell) % 3 === 2) data[i + 3] = 0;
    }
  } else weave(data, cols, rows, cell, motifColour('weave', name === 'original' ? whole : rebuild(terms, Number(name.slice(5)))));
  return webp(data, cols * cell, rows * cell);
};
