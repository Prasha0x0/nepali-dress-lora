// node check.mjs <modelsDir> <outDir> <file.glb...> : load each GLB in a real three.js page (headless Chromium) and save screenshots
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';
const [dir, out, ...files] = process.argv.slice(2);
const here = path.dirname(fileURLToPath(import.meta.url));
const nm = process.env.NODE_MODULES ?? path.join(here, 'node_modules');
const page0 = `<!doctype html><meta charset=utf8><style>body{margin:0;background:#17130f}</style><script type=importmap>{"imports":{"three":"/nm/three/build/three.module.js","three/addons/":"/nm/three/examples/jsm/"}}</script>
<script type=module>
import * as THREE from 'three'; import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'; import {MeshoptDecoder} from 'three/addons/libs/meshopt_decoder.module.js'; import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';
const r=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true}); r.setSize(innerWidth,innerHeight); r.toneMapping=THREE.NeutralToneMapping; r.toneMappingExposure=1.0; r.shadowMap.enabled=true; r.shadowMap.type=THREE.PCFShadowMap; document.body.append(r.domElement);
const s=new THREE.Scene(); s.background=new THREE.Color('#1b1612'); s.environment=new THREE.PMREMGenerator(r).fromScene(new RoomEnvironment(),.04).texture; s.environmentIntensity=.55;
const k=new THREE.DirectionalLight('#ffeedd',3.2); k.position.set(-1.8,3,2.6); k.target.position.set(0,.9,0); k.castShadow=true; k.shadow.mapSize.set(2048,2048); Object.assign(k.shadow.camera,{left:-1,right:1,top:1.2,bottom:-1.2,near:.5,far:8}); k.shadow.bias=-.0004; k.shadow.normalBias=.004; s.add(k,k.target);
const b=new THREE.DirectionalLight('#cfe0ff',2); b.position.set(2,2,-2.5); s.add(b);
const cam=new THREE.PerspectiveCamera(32,innerWidth/innerHeight,.05,30);
window.load=async f=>{ const t=performance.now(); const g=await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync('/m/'+f); if(window.cur)s.remove(window.cur); window.cur=g.scene; s.add(g.scene); g.scene.traverse(o=>{if(o.isMesh){o.castShadow=o.receiveShadow=true; for(const q of ['map','normalMap']) if(o.material[q]) o.material[q].anisotropy=8;}}); const bb=new THREE.Box3().setFromObject(g.scene); return {ms:Math.round(performance.now()-t),nodes:g.scene.children.map(c=>c.name),min:bb.min.toArray(),max:bb.max.toArray()}; };
window.view=(az,el,d,tx,ty,tz)=>{ const a=az*Math.PI/180,e=el*Math.PI/180; cam.position.set(tx+Math.sin(a)*Math.cos(e)*d,ty+Math.sin(e)*d,tz+Math.cos(a)*Math.cos(e)*d); cam.lookAt(tx,ty,tz); r.render(s,cam); return r.info.render; };
window.ready=1;
</script>`;
const types = { '.js': 'text/javascript', '.json': 'application/json' };
const srv = http.createServer((q, a) => { const u = decodeURIComponent(q.url.split('?')[0]); let f = u.startsWith('/nm/') ? path.join(nm, u.slice(4)) : u.startsWith('/m/') ? path.join(dir, u.slice(3)) : null; if (!f) { a.setHeader('content-type', 'text/html'); return a.end(page0); } if (!fs.existsSync(f)) { a.statusCode = 404; return a.end(); } a.setHeader('content-type', types[path.extname(f)] ?? 'application/octet-stream'); fs.createReadStream(f).pipe(a); }).listen(0);
const port = srv.address().port;
const br = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const pg = await br.newPage({ viewport: { width: 640, height: 960 } });
const errs = []; pg.on('console', m => { if (['error', 'warning'].includes(m.type())) errs.push(m.text().slice(0, 200)); }); pg.on('pageerror', e => errs.push(String(e).slice(0, 300)));
await pg.goto(`http://127.0.0.1:${port}/`); await pg.waitForFunction('window.ready');
fs.mkdirSync(out, { recursive: true });
for (const f of files) {
  const info = await pg.evaluate(f => window.load(f), f);
  const n = path.basename(f, '.glb');
  const V = [[-18, 6, 3.3, 0, .84, 0], [160, 6, 3.3, 0, .84, 0], [10, 4, 1.25, 0, 1.28, 0]];
  let ri; for (let i = 0; i < V.length; i++) { ri = await pg.evaluate(v => { const x = window.view(...v); return { calls: x.calls, tris: x.triangles }; }, V[i]); await pg.screenshot({ path: path.join(out, `web_${n}_${i}.jpg`), type: 'jpeg', quality: 88 }); }
  console.log(f, JSON.stringify(info), JSON.stringify(ri));
}
console.log('console problems:', JSON.stringify([...new Set(errs.filter(e => !/GPU stall|swiftshader|software WebGL/i.test(e)))]));
await br.close(); srv.close();
