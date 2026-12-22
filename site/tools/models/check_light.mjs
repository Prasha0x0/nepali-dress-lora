// node check_light.mjs <modelsDir> <outDir> <id...> : light each figure as the site does and measure the skin of the cheeks and the hands
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright'; import sharp from 'sharp';
const [dir, out, ...ids] = process.argv.slice(2);
const nm = process.env.NODE_MODULES ?? path.join(path.dirname(fileURLToPath(import.meta.url)), 'node_modules');
// the light of the places of the site (places.ts)
const RIG = {
  courtyard: { sky: '#b0a8c0', ground: '#5a3222', hemi: 1.15, key: '#ffe6c8', keyFrom: [-2.6, 3.0, 3.2], keyPower: 3.4, rim: '#a9b4ff', rimFrom: [2.8, 3.2, -2.6], rimPower: 3.4, fill: '#e8dcdc', fillPower: 1.1, env: 0.55, exposure: 1.08 },
  terraces: { sky: '#cfe5f5', ground: '#8a8a52', hemi: 1.5, key: '#fff0d2', keyFrom: [-3.4, 3.6, 2.4], keyPower: 3.3, rim: '#fff7e4', rimFrom: [2.6, 2.8, -3], rimPower: 2.2, fill: '#dfeeff', fillPower: 0.5, env: 0.8, exposure: 1.0 },
  highland: { sky: '#9fb8ee', ground: '#a9bbe0', hemi: 1.55, key: '#ffe0c0', keyFrom: [-2.8, 2.6, 3.4], keyPower: 2.4, rim: '#b9d0ff', rimFrom: [2.8, 3.4, -2.6], rimPower: 3.2, fill: '#cddcff', fillPower: 0.6, env: 0.7, exposure: 1.06 },
};
if (process.env.RIG) for (const [k, v] of Object.entries(JSON.parse(process.env.RIG))) Object.assign(RIG[k], v);
const PLACE = { 'haku-patasi': 'courtyard', 'gunyu-cholo': 'terraces', bakkhu: 'highland' };
const page0 = `<!doctype html><meta charset=utf8><style>body{margin:0}</style><script type=importmap>{"imports":{"three":"/nm/three/build/three.module.js","three/addons/":"/nm/three/examples/jsm/"}}</script>
<script type=module>
import * as T from 'three'; import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'; import {MeshoptDecoder} from 'three/addons/libs/meshopt_decoder.module.js';
const r=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true}); r.setSize(innerWidth,innerHeight); r.toneMapping=T.NeutralToneMapping; r.shadowMap.enabled=true; r.shadowMap.type=T.PCFShadowMap; document.body.append(r.domElement);
const cam=new T.PerspectiveCamera(28,innerWidth/innerHeight,.05,30); const C=h=>new T.Color(h), V=a=>new T.Vector3(...a);
window.go=async(f,l)=>{ const s=new T.Scene(); s.background=C('#4a4550');
 const S=new T.Scene(); S.add(new T.Mesh(new T.SphereGeometry(5,32,24),new T.ShaderMaterial({side:T.BackSide,uniforms:{a:{value:C(l.sky)},b:{value:C(l.ground)},k:{value:C(l.key)},d:{value:V(l.keyFrom).normalize()},r:{value:C(l.rim)},f:{value:V(l.rimFrom).normalize()}},
 vertexShader:'varying vec3 p; void main(){ p = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
 fragmentShader:'varying vec3 p; uniform vec3 a, b, k, d, r, f; void main(){ vec3 n = normalize(p); vec3 c = mix(b * 0.5, a, smoothstep(-0.25, 0.5, n.y)); c += k * 9.0 * pow(max(dot(n, d), 0.0), 40.0); c += r * 5.0 * pow(max(dot(n, f), 0.0), 30.0); gl_FragColor = vec4(c, 1.0); }'})));
 s.environment=new T.PMREMGenerator(r).fromScene(S,.02).texture; s.environmentIntensity=l.env; r.toneMappingExposure=l.exposure;
 s.add(new T.HemisphereLight(C(l.sky),C(l.ground),l.hemi),new T.AmbientLight(C(l.fill),l.fillPower));
 const k=new T.DirectionalLight(C(l.key),l.keyPower); k.position.copy(V(l.keyFrom)); k.target.position.set(0,.8,0); k.castShadow=true; k.shadow.mapSize.set(2048,2048); Object.assign(k.shadow.camera,{left:-1.2,right:1.2,top:1.4,bottom:-1.4,near:.5,far:9}); k.shadow.bias=-.0006; k.shadow.normalBias=.012; k.shadow.radius=5;
 const m=new T.DirectionalLight(C(l.rim),l.rimPower); m.position.copy(V(l.rimFrom)); m.target.position.set(0,1,0); s.add(k,k.target,m,m.target);
 const g=(await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync('/m/'+f)).scene; g.traverse(o=>{if(o.isMesh)o.castShadow=o.receiveShadow=true}); s.add(g); g.updateMatrixWorld(true);
 cam.position.set(0,1.42,1.5); cam.lookAt(0,1.36,0); cam.updateMatrixWorld(true); r.render(s,cam);
 const R=new T.Raycaster(), pts=[]; const own=o=>{while(o){if(o.name==='mannequin')return true;o=o.parent}return false};
 for(const [n,x,y] of [['cheekR',-.036,1.492],['cheekL',.036,1.492],['brow',0,1.575],['chin',.0,1.435]]){ R.set(new T.Vector3(x,y,1),new T.Vector3(0,0,-1)); const h=R.intersectObject(g,true)[0]; if(h&&own(h.object)){const q=h.point.clone().project(cam); pts.push([n,(q.x+1)/2*innerWidth,(1-q.y)/2*innerHeight,h.point.z])} }
 return pts; }; window.ready=1;
</script>`;
const types = { '.js': 'text/javascript' };
const srv = http.createServer((q, a) => { const u = decodeURIComponent(q.url.split('?')[0]); const f = u.startsWith('/nm/') ? path.join(nm, u.slice(4)) : u.startsWith('/m/') ? path.join(dir, u.slice(3)) : null; if (!f) { a.setHeader('content-type', 'text/html'); return a.end(page0); } if (!fs.existsSync(f)) { a.statusCode = 404; return a.end(); } a.setHeader('content-type', types[path.extname(f)] ?? 'application/octet-stream'); fs.createReadStream(f).pipe(a); });
await new Promise(r => srv.listen(0, '127.0.0.1', r));
const br = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const pg = await br.newPage({ viewport: { width: 720, height: 720 } }); pg.on('pageerror', e => console.log('PAGE ERROR', String(e).slice(0, 300)));
await pg.goto(`http://127.0.0.1:${srv.address().port}/`); await pg.waitForFunction('window.ready');
const lin = c => (c /= 255) <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
fs.mkdirSync(out, { recursive: true });
for (const id of ids) {
  const pl = PLACE[id], pts = await pg.evaluate(([f, l]) => window.go(f, l), [id + '.glb', RIG[pl]]);
  const png = await pg.screenshot(); await sharp(png).jpeg({ quality: 88 }).toFile(path.join(out, `light_${id}.jpg`));
  const { data, info } = await sharp(png).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  for (const [n, x, y] of pts) {
    const c = [0, 0, 0]; let k = 0; for (let j = -5; j <= 5; j++) for (let i = -5; i <= 5; i++) { const o = ((Math.round(y) + j) * info.width + Math.round(x) + i) * 3; for (let t = 0; t < 3; t++) c[t] += data[o + t]; k++; }
    const m = c.map(v => v / k); console.log(id, pl, n, '#' + m.map(v => Math.round(v).toString(16).padStart(2, '0')).join(''), 'Y', (0.2126 * lin(m[0]) + 0.7152 * lin(m[1]) + 0.0722 * lin(m[2])).toFixed(3));
  }
}
await br.close(); srv.close();
