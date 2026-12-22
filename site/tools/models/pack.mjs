// node pack.mjs <id> <buildDir> <texDir> <outDir> : textures, PBR extensions, compression, validation, models.json
import { NodeIO, Logger } from '@gltf-transform/core';
import { ALL_EXTENSIONS, KHRTextureTransform, KHRMaterialsSheen, KHRMaterialsClearcoat, EXTTextureWebP } from '@gltf-transform/extensions';
import { dedup, prune, weld, reorder, quantize, meshopt } from '@gltf-transform/functions';
import { MeshoptEncoder, MeshoptDecoder } from 'meshoptimizer';
import sharp from 'sharp';
import validator from 'gltf-validator';
import fs from 'node:fs';
import path from 'node:path';

const [id, build, tex, out] = process.argv.slice(2);
const MATS = JSON.parse(fs.readFileSync(path.join(build, id + '.materials.json'), 'utf8'));
await MeshoptEncoder.ready; await MeshoptDecoder.ready;
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.encoder': MeshoptEncoder, 'meshopt.decoder': MeshoptDecoder });

const PARTS = JSON.parse(fs.readFileSync(path.join(build, id + '.parts.json'), 'utf8'));

async function one(lite) {
  const name = id + (lite ? '-lite' : '');
  const doc = await io.read(path.join(build, name + '.raw.glb'));
  doc.setLogger(new Logger(Logger.Verbosity.ERROR));
  const root = doc.getRoot();
  root.getAsset().generator = 'nepali-dress-lora site/tools/models';
  root.getAsset().copyright = 'See the README of site/tools/models. The base mesh of the mannequin is CC0.';
  const sheenX = doc.createExtension(KHRMaterialsSheen), coatX = doc.createExtension(KHRMaterialsClearcoat);
  doc.createExtension(EXTTextureWebP).setRequired(true);
  const cache = new Map();
  async function texture(key, make) {
    if (!cache.has(key)) cache.set(key, (async () => { const b = await make(); return b && doc.createTexture(key).setImage(b).setMimeType('image/webp'); })());
    return cache.get(key);
  }
  const dims = async (f, px) => { const m = await sharp(f).metadata(); const k = Math.min(1, px / Math.max(m.width, m.height)); return [Math.max(4, Math.round(m.width * k / 4) * 4), Math.max(4, Math.round(m.height * k / 4) * 4)]; };
  for (const mat of root.listMaterials()) {
    const s = MATS[mat.getName()];
    if (!s) { console.log('NO SPEC', mat.getName()); continue; }
    mat.setDoubleSided(true).setMetallicFactor(s.metal ?? 0).setRoughnessFactor(s.rough ?? 0.8);
    mat.setBaseColorFactor([...(s.color ?? s.tint ?? [1, 1, 1]), 1]);
    const src = s.tex ?? s.normal;
    let px = s.size ?? 1024; if (lite) px = px / 2;
    if (src) {
      const f = k => path.join(tex, `${src}_${k}.png`);
      if (s.tex) {
        const [w, h] = await dims(f('color'), px);
        mat.setBaseColorTexture(await texture(`${src}_color`, () => sharp(f('color')).removeAlpha().resize(w, h, { kernel: 'lanczos3' }).webp({ quality: lite ? 74 : 84, smartSubsample: true, effort: 6 }).toBuffer()));
        if (s.flat_rough) { mat.setRoughnessFactor(s.rough).setMetallicFactor(0); } else {
        const orm = await texture(`${src}_orm`, async () => {
          const W = Math.max(4, w / 2), H = Math.max(4, h / 2);
          const g = async (k, d) => fs.existsSync(f(k)) ? sharp(f(k)).resize(W, H).greyscale().raw().toBuffer() : Buffer.alloc(W * H, d);
          const [r, m] = [await g('rough', 200), await g('metal', 0)];
          const b = Buffer.alloc(W * H * 3, 255);
          for (let i = 0; i < W * H; i++) { b[i * 3 + 1] = Math.min(255, r[i] + 255 * (s.rough_add ?? 0)); b[i * 3 + 2] = m[i]; }
          return sharp(b, { raw: { width: W, height: H, channels: 3 } }).webp({ quality: 78, effort: 6 }).toBuffer();
        });
        mat.setMetallicRoughnessTexture(orm).setRoughnessFactor(1).setMetallicFactor(fs.existsSync(f('metal')) ? 1 : (s.metal ?? 0));
        }
      }
      if (fs.existsSync(f('normal'))) {
        const npx = lite ? px / 2 : Math.min(px, 1024);
        const [w, h] = await dims(f('normal'), npx);
        if (!(lite && px <= 256)) mat.setNormalTexture(await texture(`${src}_normal`, () => sharp(f('normal')).removeAlpha().resize(w, h).webp({ quality: lite ? 70 : 80, smartSubsample: true, effort: 6 }).toBuffer())).setNormalScale(s.nscale ?? 1);
      }
    }
    if (s.sheen) mat.setExtension('KHR_materials_sheen', sheenX.createSheen().setSheenColorFactor(s.sheen).setSheenRoughnessFactor(s.sheen_r ?? 0.5));
    if (s.cc) mat.setExtension('KHR_materials_clearcoat', coatX.createClearcoat().setClearcoatFactor(s.cc).setClearcoatRoughnessFactor(0.08));
  }
  // put the uv range of each material in 0..1 and restore the scale with KHR_texture_transform, so that the uv can be quantized
  const xf = doc.createExtension(KHRTextureTransform);
  for (const mat of root.listMaterials()) {
    const infos = [mat.getBaseColorTexture() && mat.getBaseColorTextureInfo(), mat.getMetallicRoughnessTexture() && mat.getMetallicRoughnessTextureInfo(), mat.getNormalTexture() && mat.getNormalTextureInfo()].filter(Boolean);
    const prims = root.listMeshes().flatMap(m => m.listPrimitives()).filter(p => p.getMaterial() === mat);
    if (!infos.length) { for (const p of prims) p.setAttribute('TEXCOORD_0', null); continue; }
    let lo = [1e9, 1e9], hi = [-1e9, -1e9]; const el = [0, 0], seen = new Set();
    for (const p of prims) { const a = p.getAttribute('TEXCOORD_0'); for (let i = 0; i < a.getCount(); i++) { a.getElement(i, el); for (const k of [0, 1]) { lo[k] = Math.min(lo[k], el[k]); hi[k] = Math.max(hi[k], el[k]); } } }
    lo = lo.map(Math.floor); const S = hi.map((h, k) => Math.max(1, Math.ceil(h - lo[k])));
    for (const p of prims) { let a = p.getAttribute('TEXCOORD_0'); if (seen.has(a)) continue; a = a.clone(); p.setAttribute('TEXCOORD_0', a); seen.add(a); for (let i = 0; i < a.getCount(); i++) { a.getElement(i, el); a.setElement(i, [(el[0] - lo[0]) / S[0], (el[1] - lo[1]) / S[1]]); } }
    if (S[0] > 1 || S[1] > 1) for (const t of infos) t.setExtension('KHR_texture_transform', xf.createTransform().setScale(S));
  }
  await doc.transform(dedup(), prune({ keepAttributes: true, keepLeaves: true }), weld());
  await doc.transform(meshopt({ encoder: MeshoptEncoder, level: 'high', quantizePosition: 14, quantizeNormal: 10, quantizeTexcoord: 14, quantizeColor: 8 }));
  const solid = new Set(root.listNodes().filter(n => n.getMesh()?.listPrimitives().some(p => p.getIndices()?.getCount() > 0)).map(n => n.getName()));
  const lost = PARTS.parts.map(p => p.node).filter(n => !solid.has(n));
  if (lost.length) throw new Error(`${name}: parts without geometry: ${lost.join(', ')}`);
  const bytes = await io.writeBinary(doc);
  const rep = await validator.validateBytes(bytes, { maxIssues: 50 });
  let tris = 0; for (const m of root.listMeshes()) for (const p of m.listPrimitives()) tris += (p.getIndices()?.getCount() ?? p.getAttribute('POSITION').getCount()) / 3;
  const texBytes = root.listTextures().reduce((a, t) => a + t.getImage().byteLength, 0);
  const codes = {}; for (const m of rep.issues.messages) codes[m.code] = (codes[m.code] ?? 0) + 1;
  console.log(name, 'bytes', bytes.length, 'textures', texBytes, root.listTextures().length, 'tris', tris, 'draws', root.listMeshes().reduce((a, m) => a + m.listPrimitives().length, 0), 'validator', JSON.stringify({ e: rep.issues.numErrors, w: rep.issues.numWarnings, i: rep.issues.numInfos, codes }));
  if (rep.issues.numErrors) throw new Error(`${name}: ${rep.issues.numErrors} glTF errors: ${JSON.stringify(rep.issues.messages.filter(m => m.severity === 0).slice(0, 5))}`);
  return { data: bytes, file: name + '.glb', bytes: bytes.length, triangles: tris, validator: { errors: rep.issues.numErrors, warnings: rep.issues.numWarnings } };
}
fs.mkdirSync(out, { recursive: true });
const desktop = await one(false), lite = await one(true);
// both files are good: now replace the old ones
for (const x of [desktop, lite]) { const f = path.join(out, x.file); fs.writeFileSync(f + '.tmp', x.data); fs.renameSync(f + '.tmp', f); delete x.data; }
fs.copyFileSync(path.join(build, id + '-points.bin'), path.join(out, id + '-points.bin'));
const mj = path.join(out, 'models.json');
const all = fs.existsSync(mj) ? JSON.parse(fs.readFileSync(mj, 'utf8')) : { version: 1, units: 'm', up: '+Y', front: '+Z', compression: 'EXT_meshopt_compression, KHR_mesh_quantization', textures: 'WebP', models: [] };
const { parts: P, ...rest } = PARTS;
const entry = { ...rest, glb: desktop.file, lite: lite.file, points: id + '-points.bin', files: { desktop, lite, points: { bytes: fs.statSync(path.join(out, id + '-points.bin')).size, stride: 12 } }, posters: fs.existsSync(out) ? fs.readdirSync(out).filter(f => f.startsWith(id + '_') && /\.(jpg|webp|avif)$/.test(f)).sort() : [], parts: P };
all.models = all.models.filter(m => m.id !== id); all.models.push(entry);
all.models.sort((a, b) => ['haku-patasi', 'gunyu-cholo', 'bakkhu'].indexOf(a.id) - ['haku-patasi', 'gunyu-cholo', 'bakkhu'].indexOf(b.id));
delete all.updated; // an old field: the same input gives the same file
fs.writeFileSync(mj, JSON.stringify(all, null, 1));
