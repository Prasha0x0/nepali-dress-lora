import { access, rename, rm } from 'node:fs/promises';
import sharp from 'sharp';

async function publish(image, destination) {
  const temporary = `${destination}.${process.pid}.tmp`;
  try {
    await image.toFile(temporary);
    await rename(temporary, destination);
    console.log(destination);
  } finally {
    await rm(temporary, { force: true });
  }
}

const paper = '#f7f3ea';
await publish(
  sharp('public/favicon.svg', { density: 384 })
    .resize(180, 180, { fit: 'contain', background: paper })
    .flatten({ background: paper })
    .png(),
  'public/apple-touch-icon.png',
);

const source = 'src/assets/og-source.jpg';
const present = await access(source).then(() => true, error => {
  if (error.code === 'ENOENT') return false;
  throw error;
});
if (present) {
  await publish(
    sharp(source).autoOrient().resize(1200, 630, { fit: 'cover' }).jpeg({ quality: 88, mozjpeg: true }),
    'public/og.jpg',
  );
}
