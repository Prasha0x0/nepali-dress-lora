import { mkdir, writeFile } from 'node:fs/promises';
import { resolve, join } from 'node:path';
import { Color, SRGBColorSpace } from 'three';

const destination = process.argv[2];
if (!destination) throw new Error('Usage: node scripts/make-standins.mjs <output-folder>');

const TAU = 2 * Math.PI;
const POINT_COUNT = 48_000;
const mix = (a, b, t) => a + (b - a) * t;
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const fract = x => x - Math.floor(x);
const lerp3 = (a, b, t) => a.map((x, k) => mix(x, b[k], t));
const add = (a, b) => a.map((x, k) => x + b[k]);
const sub = (a, b) => a.map((x, k) => x - b[k]);
const scale = (a, s) => a.map(x => x * s);
const cross = ([x, y, z], [u, v, w]) => [y * w - z * v, z * u - x * w, x * v - y * u];
const unit = a => scale(a, 1 / (Math.hypot(...a) || 1));
const rgb = hex => new Color(hex).toArray();
const tint = (c, f) => c.map(x => clamp(x * f));
const C = Object.fromEntries(Object.entries({
  ink: '#202026', coal: '#28252a', red: '#ac202b', scarlet: '#da192b',
  velvet: '#951325', cherry: '#a81924', rose: '#df4a49', ivory: '#f4f0df',
  linen: '#e8e3d3', cream: '#f5eddc', ochre: '#d3ab69', yellow: '#ffd200',
  gold: '#e8b74e', brass: '#a86c29', green: '#167344', leaf: '#60a34a',
  blue: '#518cc3', navy: '#213e82', brocade: '#394f91', lightBlue: '#6475a0',
  coral: '#c84e38', turquoise: '#39abac', agate: '#513a31', wine: '#702137'
}).map(([k, hex]) => [k, rgb(hex)]));

// The last two coordinates are horizontal and front-to-back half-widths in metres.
const figure = [
  [.66, .163, .112], [.78, .188, .128], [.85, .181, .121],
  [.96, .137, .096], [1.02, .128, .088], [1.09, .142, .103],
  [1.17, .168, .127], [1.22, .174, .133], [1.27, .166, .115],
  [1.31, .178, .094], [1.345, .182, .080], [1.366, .146, .072],
  [1.388, .079, .059], [1.40, .061, .050]
];

function profile(rows, y) {
  if (y <= rows[0][0]) return rows[0].slice(1);
  for (let i = 1; i < rows.length; i++) {
    const lo = rows[i - 1], hi = rows[i];
    if (y <= hi[0]) {
      const t = (y - lo[0]) / (hi[0] - lo[0]);
      return [mix(lo[1], hi[1], t), mix(lo[2], hi[2], t)];
    }
  }
  return rows.at(-1).slice(1);
}

function body(angle, y, offset = 0) {
  const [rx, rz] = profile(figure, y);
  return [(rx + offset) * Math.sin(angle), y, (rz + offset) * Math.cos(angle)];
}

function chest(x, y, offset, side = 1) {
  const [rx, rz] = profile(figure, y);
  const z = (rz + offset) * Math.sqrt(Math.max(0, 1 - (x / (rx + offset)) ** 2));
  return [x, y, side * z];
}

function part(id, kind, en, ne, roman, sentence, hotspot, explode, azimuth, distance) {
  return { id, node: id, kind, en, ne, roman, sentence, hotspot, explode, view: { azimuth, distance } };
}

const garment = (...a) => part(a[0], 'garment', ...a.slice(1));
const ornament = (...a) => part(a[0], 'ornament', ...a.slice(1));
const catalog = {
  'haku-patasi': [
    garment('sari', 'Black sari', 'हाकु पटासी', 'haku patasi', 'The black sari has front pleats and a red border at the shin.', [.05,.42,.18], [0,-.10,.22], .28, 1.35),
    garment('cholo', 'Black blouse', 'चोलो', 'cholo', 'Newar women wear a red or black blouse with the sari.', [-.21,1.19,.025], [-.13,.13,-.04], -.5, 1.04),
    garment('patuka', 'White sash', 'पटुका', 'patuka', 'The waist sash can be white or red.', [.08,.975,.11], [.22,0,.08], .35,.86),
    garment('ga', 'White shawl', 'गा', 'ga', 'A shawl called a ga accompanies the sari.', [.085,1.26,.14], [.18,.13,.17], .28,1.05),
    ornament('beads', 'Red bead strands', 'रातो माला', 'rato mala', 'Red beads are part of the Haku Patasi ornaments.', [-.051,1.245,.17], [-.11,.19,.26], -.28,.7),
    ornament('tayo', 'Gold pendant', 'तायो', 'tayo', 'Newar women wear gold ornaments with the red beads.', [0,1.18,.18], [.09,.04,.37], .10,.62)
  ],
  'gunyu-cholo': [
    garment('gunyu', 'Floral wrap skirt', 'गुन्यु', 'gunyu', 'The bright red wrap skirt carries large flowers in several colours.', [.09,.52,.18], [0,-.11,.22], .20,1.55),
    garment('cholo', 'Cross-over blouse', 'चौबन्दी चोलो', 'chaubandi cholo', 'The red velvet blouse crosses at the front and ties at the side.', [.15,1.13,.085], [.13,.13,-.04], .63,1.02),
    garment('patuka', 'Yellow sash', 'पटुका', 'patuka', 'A wide bright yellow sash winds around the waist.', [-.06,.976,.12], [-.23,0,.10], -.3,.91),
    ornament('pote', 'Glass bead strands', 'पोते', 'pote', 'Long strands of green and yellow glass beads lie over the blouse.', [-.07,1.21,.14], [-.18,.12,.25], -.26,.8),
    ornament('tilhari', 'Gold cylinder', 'तिलहरी', 'tilhari', 'The gold cylinder hangs on the long pote.', [0,1.12,.14], [.11,.04,.35], .20,.63),
    ornament('kantha', 'Gold choker', 'कण्ठ', 'kantha', 'The kantha sits close to the neck.', [0,1.327,.11], [.07,.24,.17], .14,.65),
    garment('majetro', 'Shawl', 'मजेत्रो', 'majetro', 'A majetro can accompany the skirt, blouse and sash.', [.10,1.18,-.14], [-.08,.08,-.24], 2.8,1.25)
  ],
  'bakkhu': [
    garment('robe', 'Brocade robe', 'बख्खु', 'bakkhu', 'The sleeveless brocade robe crosses at the front and reaches the floor.', [-.17,.48,.08], [0,-.07,-.18], -.60,1.75),
    garment('blouse', 'Silk blouse', 'होन्जु', 'honju', 'The cream silk blouse has a crossed collar and wide turned-back cuffs.', [-.24,.88,.09], [-.13,.14,0], -.54,1.24),
    garment('belt', 'Brocade tie', 'पेटी', 'peti', 'A tie of the same cloth fastens the robe at the waist.', [.14,.985,.04], [.23,.02,.05], .75,.88),
    garment('pangden', 'Striped apron', 'पाङ्देन', 'pangden', 'Married women wear a front apron with three panels of narrow horizontal stripes.', [.075,.57,.18], [0,-.05,.29], .12,1.32),
    ornament('beads', 'Coral, turquoise and dzi beads', 'मुगा, फिरोजा र जी', 'muga, firoja ra dzi', 'The necklace combines coral, turquoise and patterned dzi beads.', [.06,1.25,.15], [-.16,.17,.22], .3,.78),
    ornament('ghau', 'Gold pendant box', 'घौ', 'ghau', 'A square gold pendant box hangs on the chest.', [0,1.205,.18], [.12,.09,.34], .20,.63)
  ]
};

class Mesh {
  constructor(meta, lite) {
    this.meta = meta;
    this.lite = lite;
    this.p = [];
    this.n = [];
    this.c = [];
    this.indices = [];
  }

  detail(full, small) { return this.lite ? small : full; }

  vertex(p, c) {
    const i = this.p.length;
    this.p.push(p.map(Math.fround));
    this.n.push([0,0,0]);
    this.c.push(c);
    return i;
  }

  triangle(a, b, c) {
    const face = cross(sub(this.p[b], this.p[a]), sub(this.p[c], this.p[a]));
    if (Math.hypot(...face) < 1e-13) return;
    this.indices.push(a,b,c);
    for (const i of [a,b,c]) this.n[i] = add(this.n[i], face);
  }

  // A periodic grid shares its seam vertices, including their area-weighted normals.
  grid(nu, nv, periodic, position, color) {
    const start = this.p.length;
    const stride = periodic ? nu : nu + 1;
    for (let j = 0; j <= nv; j++) {
      for (let i = 0; i < stride; i++) {
        const u = i / nu, v = j / nv;
        const p = position(u,v);
        this.vertex(p, typeof color === 'function' ? color(u,v,p) : color);
      }
    }
    for (let j = 0; j < nv; j++) {
      for (let i = 0; i < nu; i++) {
        const a = start + j * stride + i;
        const b = start + j * stride + (i + 1) % stride;
        this.triangle(a,b,b + stride);
        this.triangle(a,b + stride,a + stride);
      }
    }
  }
}

function tube(m, path, radius, color, rings, sides = m.detail(10,7)) {
  m.grid(sides,rings,true,(u,v) => {
    const p = path(v);
    const axis = unit(sub(path(Math.min(1,v+.0002)),path(Math.max(0,v-.0002))));
    const ref = Math.abs(axis[2]) < .91 ? [0,0,1] : [1,0,0];
    const right = unit(cross(axis,ref));
    const forward = cross(right,axis);
    const r = typeof radius === 'function' ? radius(v) : radius;
    return add(p,add(scale(right,r[0]*Math.sin(TAU*u)),scale(forward,r[1]*Math.cos(TAU*u))));
  },color);
}

function ellipsoid(m, p, r, color, sides = m.detail(10,7), bands = m.detail(6,4)) {
  const at = (u,v) => {
    const a = TAU*u, b = Math.PI*(v-.5);
    return add(p,[r[0]*Math.sin(a)*Math.cos(b),r[1]*Math.sin(b),r[2]*Math.cos(a)*Math.cos(b)]);
  };
  const shade = (u,v) => typeof color === 'function' ? color(u,v) : color;
  const bottom = m.vertex(at(0,0),shade(0,0));
  const start = bottom+1;
  for (let j=1;j<bands;j++) {
    for (let i=0;i<sides;i++) m.vertex(at(i/sides,j/bands),shade(i/sides,j/bands));
  }
  const top = m.vertex(at(0,1),shade(0,1));
  for (let i=0;i<sides;i++) {
    const next=(i+1)%sides;
    m.triangle(bottom,start+next,start+i);
    let a=start+i, b=start+next;
    for (let j=1;j<bands-1;j++,a+=sides,b+=sides) {
      m.triangle(a,b,b+sides);
      m.triangle(a,b+sides,a+sides);
    }
    m.triangle(a,b,top);
  }
}

const hems = { sari:.314, gunyu:.087, robe:.021 };
function skirtPoint(id, u, v) {
  const a = TAU*u, front = Math.max(0,Math.cos(a));
  const y = mix(hems[id],1.013,v);
  const width = id === 'robe' ? .211 : id === 'sari' ? .241 : .266;
  const [rx,rz] = profile([
    [hems[id],width,width*.74],[.55,mix(width,.198,.48),.15],
    [.78,.193,.139],[.85,.191,.132],[.97,.146,.107],[1.013,.139,.101]
  ],y);
  const phase = a+.023*Math.sin(2*a+3*v)+.035*v;
  const rib = (n, shift, exponent) => ((1+Math.cos(n*phase+shift))*.5)**exponent;
  const folds = (1-v)**.73 * (
    .012*rib(id==='robe'?12:16,0,2.8)+.004*rib(9,.9,2)
    + (id==='sari'?.031:.013)*front**7*rib(29,.6,2.1)
  );
  const fall = (1-v)**3*(.005*Math.cos(7*a+.3)+.003*Math.cos(13*a));
  return [(rx+folds)*Math.sin(a),y+fall,(rz+folds)*Math.cos(a)];
}

const flowers = [C.blue,C.ivory,C.yellow,C.rose];
function floral(u,v) {
  const row = Math.floor(v*6.7);
  const tile = u*13+(row%2)*.5;
  const col = Math.floor(tile);
  const x = (fract(tile)-.5)*2, y = (fract(v*6.7)-.5)*2;
  const a = Math.atan2(y,x)+.55*((col+row)%3);
  const d = Math.hypot(x,y);
  if (d<.17) return C.yellow;
  if (d < .47+.18*Math.cos(5*a)) return flowers[(col+3*row)%4];
  if (((Math.abs(x)-.54)/.28)**2+((y+.49-.4*Math.abs(x))/.17)**2 < 1) return C.leaf;
  return C.scarlet;
}

function brocade(u,v) {
  const row=Math.floor(v*20);
  const x=2*fract(18*u+.5*(row%2))-1, y=2*fract(v*20)-1;
  const d=Math.hypot(x,y), a=Math.atan2(y,x);
  if (Math.abs(d-.42-.12*Math.cos(4*a))<.14) return C.brocade;
  return d<.14 ? C.lightBlue : C.navy;
}

function skirt(m,id) {
  const n = m.detail(222,112), rows=m.detail(118,58);
  const surface=(u,v)=>skirtPoint(id,u,v);
  const colour = (u,v) => {
    if (id==='gunyu') return floral(u,v);
    if (id==='robe') return brocade(u,v);
    return v<.146 ? C.red : C.ink;
  };
  m.grid(n,rows,true,surface,colour);
  // Turn the cut edge under the skirt, leaving an open cavity at the bottom.
  m.grid(n,4,true,(u,v)=>{
    const p=surface(u,0), a=TAU*u, b=Math.PI*v;
    const inset=.003*(1+Math.cos(b));
    return [p[0]-inset*Math.sin(a),p[1]-.003*Math.sin(b),p[2]-inset*Math.cos(a)];
  }, id==='sari'?C.red:id==='robe'?C.navy:C.scarlet);
  if (id==='sari') {
    for (const v0 of [.019,.030,.126,.136]) {
      m.grid(n,1,true,(u,v)=>{
        const p=surface(u,v0+.0034*v);
        return add(p,[.0012*Math.sin(TAU*u),0,.0012*Math.cos(TAU*u)]);
      },C.linen);
    }
  }
  // The outer selvage of the wrap follows the fall of the underlying cloth.
  m.grid(4,m.detail(65,32),false,(u,v)=>{
    const t=.105+.065*v+.008*u;
    const p=surface(t,v);
    return add(p,[.002*Math.sin(TAU*t),0,.002*Math.cos(TAU*t)]);
  },id==='sari'?C.coal:id==='robe'?C.brocade:C.cherry);
}

function armPath(s,v) {
  return [s*(.256-.079*v+.013*Math.sin(Math.PI*v)),
    .807+.527*v, .085*(1-v)**1.4-.020*Math.sin(Math.PI*v)];
}

function sleeve(m,s,style) {
  const silk=style==='silk', velvet=style==='velvet';
  const base=silk?C.cream:velvet?C.velvet:C.coal;
  const path=v=>armPath(s,v);
  function size(v) {
    const [r,z]=profile([[0,.031,.029],[.35,.042,.041],[.50,.045,.045],
      [.75,.050,.055],[.91,.061,.067],[1,.044,.052]],v);
    const ripple=.0018*Math.cos(30*v+s)*(1-v);
    return [r+ripple,z+ripple];
  }
  tube(m,path,size,base,m.detail(36,19),m.detail(32,18));
  // Curve the sleeve head up and inward over the shoulder.
  tube(m,t=>[s*mix(.177,.138,t),1.334+.026*Math.sin(t*Math.PI/2),0],
    t=>[mix(.044,.019,t),mix(.052,.035,t)],base,8,m.detail(32,18));
  const height=silk?.155:.060;
  tube(m,t=>path(t*height),t=>{
    const r=size(t*height), turn=silk?.010+.004*Math.cos(Math.PI*t):.003;
    return [r[0]+turn,r[1]+turn];
  },silk?C.linen:velvet?C.cherry:C.red,8,m.detail(32,18));
  for (const v of [0,height*.90]) {
    tube(m,t=>path(v+.007*t),t=>{
      const r=size(v+.007*t);
      return [r[0]+(silk?.015:.004),r[1]+(silk?.015:.004)];
    },silk?C.ochre:velvet?C.rose:C.cherry,1,m.detail(32,18));
  }
}

function bodice(m,style) {
  const robe=style==='robe', silk=style==='silk', dark=style==='black';
  const base=robe?C.navy:silk?C.cream:dark?C.coal:C.velvet;
  const edge=robe?C.brocade:silk?C.linen:dark?C.red:C.cherry;
  const offset=robe?.017:silk?.003:.008;
  // Front and back panels part above the underarm and meet again at the shoulder.
  function panel(side,u,v) {
    const cut=Math.sin(Math.PI*clamp((v-.62)/.38))*(robe?.67:.47);
    const a=(side===1?0:Math.PI)+(u-.5)*(Math.PI-2*cut);
    const mid=Math.max(0,Math.cos((u-.5)*Math.PI));
    const neck=side===1?(robe?.185:dark?.053:.066):.025;
    const top=1.386-neck*mid**4;
    const y=mix(.966,top,v);
    return body(a,y,offset);
  }
  for (const side of [1,-1]) {
    const grid=(u,v)=>panel(side,u,v);
    m.grid(m.detail(64,33),m.detail(45,21),false,grid,
      robe?(u,v)=>brocade(u*.5,v*.42):base);
    const lip=(u,v)=>{
      const p=grid(u,1-.018*(1-v));
      return add(p,[.0018*Math.sin((side===1?0:Math.PI)+(u-.5)*Math.PI),0,
        side*.0018*Math.cos((u-.5)*Math.PI)]);
    };
    m.grid(m.detail(64,33),2,false,lip,edge);
  }
  if (!dark) {
    // Lay two collars on the front. The upper lap continues to the side fastening.
    for (const side of [-1,1]) {
      const low=side===1?(robe?1.003:silk?1.192:1.074):(robe?1.197:silk?1.27:1.234);
      const high=robe?1.352:1.381;
      m.grid(6,m.detail(54,28),false,(u,v)=>{
        const y=mix(low,high,v);
        const x=side*mix(robe?.135:silk?.09:.142,-.061,v) + (u-.5)*(silk?.020:.014);
        return chest(x,y,offset+.003+side*.001+.0015*Math.sin(Math.PI*u));
      },(u)=>u<.22 ? (robe?C.lightBlue:silk?C.ochre:C.rose):edge);
    }
  }
  if (!robe) for (const s of [-1,1]) sleeve(m,s,style);
  if (style==='velvet') {
    for (let k=0;k<4;k++) {
      const y=1.083+.024*k, angle=1.04+.083*k;
      const start=body(angle,y,.013);
      for (const sign of [-1,1]) {
        tube(m,t=>add(start,[.024*t,.011*Math.sin(Math.PI*t)-.032*t,
          sign*.014*Math.sin(2.6*t)+.005]),t=>[.0038-.0014*t,.0023],C.rose,9,6);
      }
    }
  }
}

function sash(m,style) {
  const belt=style==='belt', tall=style==='yellow';
  const lo=belt?.971:tall?.922:.940, hi=belt?1.011:tall?1.038:1.030;
  const base=belt?C.navy:tall?C.yellow:C.ivory;
  const at=(u,v)=>{
    const a=TAU*u;
    const warp=.009*Math.sin(a+.3)+.003*Math.sin(3*a+v);
    const y=mix(lo,hi,v)+warp;
    const phase=TAU*((belt?2:4)*v)+2.3*Math.sin(a)+a;
    const d=.023+.005*Math.cos(phase)+.0016*Math.cos(2*phase);
    return body(a,y,d);
  };
  m.grid(m.detail(112,60),m.detail(41,22),true,at,(u,v)=>
    tint(base,.92+.08*Math.cos(TAU*((belt?2:4)*v+u)+2.3*Math.sin(TAU*u))));
  const knot=at(.216,.51);
  ellipsoid(m,knot,[.024,.021,.021],base);
  for (const s of [-1,1]) {
    m.grid(8,m.detail(29,15),false,(u,v)=>{
      const y=knot[1]-(1-v)*(s===1?.135:.094);
      const a=1.34+s*.20*(1-v)+(u-.5)*.16;
      return body(a,y,.030+.014*(1-v)+.004*Math.sin(u*TAU+v*3));
    },belt?(u,v)=>brocade(u*.07,v*.12):base);
  }
}

function shawl(m,ga) {
  if (ga) {
    // The same strip goes up the front, turns over the left shoulder and falls behind it.
    const at=(u,v)=>{
      const across=(u-.5);
      if (v<=.50) {
        const t=v*2;
        const y=mix(.986,1.357,t)+.023*across;
        const x=mix(-.119,.121,t)+across*mix(.095,.073,t);
        return chest(x,y,.023+.004*Math.cos(u*TAU*3+t));
      }
      if (v<.63) {
        const t=(v-.5)/.13, x=.121+.073*across, y=1.357+.023*across;
        const p=chest(x,y,.023+.004*Math.cos(u*TAU*3+1));
        return [x,y+.022*Math.sin(Math.PI*t),p[2]*Math.cos(Math.PI*t)];
      }
      const t=(v-.63)/.37, x=mix(.121,.027,t)+mix(.073,.104,t)*across;
      return chest(x,mix(1.357+.023*across,.956+.013*across,t),
        .023+.004*Math.cos(u*TAU*3+1+t),-1);
    };
    m.grid(m.detail(26,14),m.detail(100,50),false,at,
      u=>u<.06||u>.94?C.linen:C.ivory);
  } else {
    m.grid(m.detail(120,64),m.detail(37,19),false,(u,v)=>{
      const a=mix(-2.17,2.17,u), end=Math.abs(Math.sin(a*.68));
      const y=1.31-.053*Math.cos(a)-.108*end**3
        -(1-v)*(.223-.103*end)+.008*Math.cos(10*a)*(1-v);
      const r=.006*Math.cos(17*a+2*v)*(1-v);
      return [(.227+.031*(1-v)+r)*Math.sin(a),y,-(.135+r+.021*(1-v))*Math.cos(a)];
    },(u,v)=>v<.045||v>.95||u<.015||u>.985?C.ochre:v<.10?C.cherry:C.wine);
  }
}

function apron(m) {
  const palette=[C.navy,C.turquoise,C.wine,C.rose,C.gold,C.green,C.ink,C.blue,C.linen];
  const widths=[.29,.10,.17,.09,.07,.10,.18];
  for (let panel=0;panel<3;panel++) {
    // Duplicate vertices along colour changes to keep the woven stripes sharp at both LODs.
    for (let repeat=0;repeat<9;repeat++) {
      let bottom=0;
      for (let i=0;i<widths.length;i++) {
        const low=(repeat+bottom)/9;
        bottom+=widths[i];
        const high=(repeat+bottom)/9;
        m.grid(m.detail(22,12),2,false,(u,v)=>{
          const t=mix(low,high,v);
          const a=((panel+u)/3-.5)*mix(1.48,1.75,t);
          const y=mix(.284,.979,t)+.003*(panel%2)+.004*Math.sin(a*5);
          const p=skirtPoint('robe',a/TAU,clamp((y-hems.robe)/(1.013-hems.robe)));
          const lift=.010+.002*Math.cos(u*TAU*2)+.002*Math.sin(t*9);
          return [p[0]+lift*Math.sin(a),y,p[2]+lift*Math.cos(a)];
        },u=>u<.035||u>.965?C.ink:palette[(i+2*(repeat%3)+panel)%palette.length]);
      }
    }
  }
}

// Front necklace arcs use a catenary in x and follow the chest in depth.
// A smaller return arc completes each loop across the back of the neck.
function strand(m,low,span,rad,count,choose,lift=0) {
  const top=1.367;
  const depth=.015+lift;
  const at=t=>{
    const x=span*t, y=low+(top-low)*(Math.cosh(1.62*t)-1)/(Math.cosh(1.62)-1);
    return chest(x,y,depth);
  };
  function beadsOn(path,n,offset) {
    // Space beads by arc length, including on the steep ends of the catenary.
    const samples=Array.from({length:161},(_,i)=>path(i/160));
    const lengths=[0];
    for(let i=1;i<samples.length;i++) lengths.push(lengths[i-1]+Math.hypot(...sub(samples[i],samples[i-1])));
    let k=1;
    for(let j=0;j<n;j++){
      const d=(j+.5)/n*lengths.at(-1);
      while(k<160 && lengths[k]<d) k++;
      const p=lerp3(samples[k-1],samples[k],(d-lengths[k-1])/(lengths[k]-lengths[k-1]));
      ellipsoid(m,p,[rad,rad*1.05,rad],choose(j+offset),m.detail(8,6),m.detail(5,4));
    }
    tube(m,path,[rad*.35,rad*.35],choose(0) instanceof Function ? C.agate : choose(0),m.detail(44,25),6);
  }
  beadsOn(t=>at(2*t-1),count,0);
  const end=at(1);
  beadsOn(t=>{
    const a=Math.PI*t;
    return [span*Math.cos(a)+.017*Math.sin(2*a),top+.022*Math.sin(a),
      end[2]-.17*Math.sin(a)];
  },Math.ceil(count*.56),count);
}

function box(m,center,r,color) {
  for (const [axis,a,b] of [[0,1,2],[1,2,0],[2,0,1]]) {
    for(const side of [-1,1]) {
      m.grid(1,1,false,(u,v)=>{
        const p=center.slice();
        p[axis]+=side*r[axis];
        p[a]+=(2*u-1)*side*r[a];
        p[b]+=(2*v-1)*r[b];
        return p;
      },color);
    }
  }
}

function jewellery(m,dress,id) {
  if (id==='kantha') {
    strand(m,1.322,.070,.0054,28,()=>C.gold);
  } else if (id==='pote') {
    for(let i=0;i<3;i++) strand(m,1.125+.017*i,.085+.006*i,.0042,66-i*3,
      j=>(i===1||j%17===0)?C.yellow:C.green,.0015*i);
  } else if(id==='beads' && dress==='haku-patasi') {
    for(let i=0;i<3;i++) strand(m,1.203+.017*i,.082+.005*i,.0049,46-i*2,
      j=>j%5===0?C.rose:C.cherry,.014);
  } else if(id==='beads') {
    strand(m,1.23,.087,.0088,25,j=>{
      if(j%7===3) return (u,v)=>Math.abs(v-.5)<.16&&Math.cos(TAU*2*u)>.1?C.ivory:C.agate;
      return j%4===2?C.turquoise:C.coral;
    },.010);
  } else if(id==='tilhari') {
    const p=chest(0,1.125,.015);
    const path=t=>add(p,[(t-.5)*.058,0,.004]);
    tube(m,path,t=>{
      const r=.009+.002*Math.cos(TAU*4*t);
      return [r,r];
    },(u,v)=>Math.cos(8*Math.PI*v)>.65?C.brass:C.gold,20,16);
    for(const x of [-.029,.029]) ellipsoid(m,add(p,[x,0,.004]),[.004,.011,.011],C.gold);
  } else if(id==='tayo') {
    const p=chest(0,1.203,.029);
    ellipsoid(m,add(p,[0,-.017,.006]),[.025,.025,.007],C.gold,18,9);
    ellipsoid(m,add(p,[0,-.018,.013]),[.009,.012,.003],C.cherry);
    for(const s of [-1,0,1]) ellipsoid(m,add(p,[s*.012,-.041+.005*Math.abs(s),.006]),[.003,.006,.003],C.gold);
  } else {
    const p=chest(0,1.23,.025);
    ellipsoid(m,add(p,[0,-.006,0]),[.007,.011,.004],C.gold);
    const c=add(p,[0,-.034,.003]);
    box(m,c,[.024,.024,.008],C.brass);
    box(m,add(c,[0,0,.008]),[.021,.021,.0025],C.gold);
    ellipsoid(m,add(c,[0,0,.011]),[.009,.011,.003],C.turquoise);
    for(const x of [-.016,.016]) for(const y of [-.016,.016])
      ellipsoid(m,add(c,[x,y,.011]),[.0028,.0028,.002],C.brass);
  }
}

function build(dress,lite) {
  return catalog[dress].map(meta=>{
    const m=new Mesh(meta,lite), id=meta.id;
    switch(id) {
      case 'sari': case 'gunyu': skirt(m,id); break;
      case 'robe': skirt(m,id); bodice(m,'robe'); break;
      case 'blouse': bodice(m,'silk'); break;
      case 'cholo': bodice(m,dress==='haku-patasi'?'black':'velvet'); break;
      case 'patuka': sash(m,dress==='haku-patasi'?'white':'yellow'); break;
      case 'belt': sash(m,'belt'); break;
      case 'ga': case 'majetro': shawl(m,id==='ga'); break;
      case 'pangden': apron(m); break;
      default: jewellery(m,dress,id);
    }
    m.n=m.n.map(n=>Math.hypot(...n)>0?unit(n):[0,1,0]);
    return m;
  });
}

function bounds(positions) {
  const min=[Infinity,Infinity,Infinity], max=[-Infinity,-Infinity,-Infinity];
  for(const p of positions) for(let k=0;k<3;k++) {
    min[k]=Math.min(min[k],p[k]);
    max[k]=Math.max(max[k],p[k]);
  }
  return {min,max};
}

function material(dress,meta) {
  const gold=['tayo','tilhari','kantha','ghau'].includes(meta.id);
  const glass=meta.kind==='ornament'&&!gold;
  const velvet=dress==='gunyu-cholo'&&meta.id==='cholo';
  const silk=['robe','belt','blouse'].includes(meta.id);
  const mat={
    name:meta.id,doubleSided:true,
    pbrMetallicRoughness:{
      baseColorFactor:[1,1,1,1],metallicFactor:gold?.82:0,
      roughnessFactor:gold?.29:glass?.24:velvet?.92:silk?.48:.86
    }
  };
  if (velvet||silk) mat.extensions={KHR_materials_sheen:{
    sheenColorFactor:velvet?[.30,.045,.05]:[.13,.13,.12],
    sheenRoughnessFactor:velvet?.84:.55
  }};
  return mat;
}

function glb(dress,meshes) {
  const doc={asset:{version:'2.0',generator:'make-standins'},scene:0,
    scenes:[{nodes:[]}],nodes:[],meshes:[],materials:[],accessors:[],bufferViews:[],buffers:[]};
  const chunks=[];
  let length=0;
  function append(bytes,target) {
    const i=doc.bufferViews.length;
    doc.bufferViews.push({buffer:0,byteOffset:length,byteLength:bytes.length,target});
    chunks.push(bytes);
    const pad=(4-bytes.length%4)%4;
    if(pad) chunks.push(Buffer.alloc(pad));
    length+=bytes.length+pad;
    return i;
  }
  function accessor(bytes,target,type,count,componentType,extra={}) {
    const bufferView=append(bytes,target);
    return doc.accessors.push({bufferView,type,count,componentType,...extra})-1;
  }
  function float3(values,extra) {
    const data=Buffer.alloc(values.length*12);
    values.forEach((v,i)=>v.forEach((x,k)=>data.writeFloatLE(x,12*i+4*k)));
    return accessor(data,34962,'VEC3',values.length,5126,extra);
  }
  for(const [i,m] of meshes.entries()) {
    const position=float3(m.p,bounds(m.p)), normal=float3(m.n);
    const colors=Buffer.alloc(m.c.length*8,255);
    m.c.forEach((c,j)=>c.forEach((x,k)=>colors.writeUInt16LE(Math.round(clamp(x)*65535),8*j+2*k)));
    const color=accessor(colors,34962,'VEC4',m.c.length,5123,{normalized:true});
    const wide=m.p.length>=65536, size=wide?4:2;
    const data=Buffer.alloc(m.indices.length*size);
    m.indices.forEach((x,j)=>data.writeUIntLE(x,j*size,size));
    const indices=accessor(data,34963,'SCALAR',m.indices.length,wide?5125:5123);
    const mat=material(dress,m.meta);
    if(mat.extensions) doc.extensionsUsed=['KHR_materials_sheen'];
    doc.materials.push(mat);
    doc.meshes.push({name:m.meta.id,primitives:[{
      attributes:{POSITION:position,NORMAL:normal,COLOR_0:color},indices,material:i
    }]});
    doc.nodes.push({name:m.meta.node,mesh:i});
    doc.scenes[0].nodes.push(i);
  }
  doc.buffers.push({byteLength:length});
  const json=Buffer.from(JSON.stringify(doc),'utf8'), jsonSize=Math.ceil(json.length/4)*4;
  const total=28+jsonSize+length;
  const header=Buffer.alloc(20);
  header.write('glTF',0,'ascii');
  header.writeUInt32LE(2,4);
  header.writeUInt32LE(total,8);
  header.writeUInt32LE(jsonSize,12);
  header.write('JSON',16,'ascii');
  const binHeader=Buffer.alloc(8);
  binHeader.writeUInt32LE(length,0);
  binHeader.write('BIN\0',4,'ascii');
  return Buffer.concat([header,json,Buffer.alloc(jsonSize-json.length,32),binHeader,...chunks],total);
}

function seededRandom(name) {
  let state=2166136261;
  for(const c of name) state=Math.imul(state^c.charCodeAt(0),16777619);
  return ()=>{
    state=(state+0x6d2b79f5)>>>0;
    let n=Math.imul(state^(state>>>15),state|1);
    n^=n+Math.imul(n^(n>>>7),n|61);
    return ((n^(n>>>14))>>>0)/4294967296;
  };
}

function points(dress,meshes) {
  const random=seededRandom(dress);
  const areas=[], faces=[];
  let total=0;
  for(const [partIndex,m] of meshes.entries()) {
    for(let i=0;i<m.indices.length;i+=3) {
      const a=m.p[m.indices[i]], b=m.p[m.indices[i+1]], c=m.p[m.indices[i+2]];
      total+=.5*Math.hypot(...cross(sub(b,a),sub(c,a)));
      areas.push(total);
      faces.push([partIndex,i]);
    }
  }
  const bb=bounds(meshes.flatMap(m=>m.p));
  const bytes=Buffer.alloc(POINT_COUNT*12);
  const srgb=new Color();
  let tri=0;
  // Stratify by total area, then shuffle complete records for progressive loading.
  for(let i=0;i<POINT_COUNT;i++) {
    const sample=total*(i+random())/POINT_COUNT;
    while(tri+1<areas.length && areas[tri]<=sample) tri++;
    const [partIndex,j]=faces[tri], m=meshes[partIndex];
    const a=m.indices[j], b=m.indices[j+1], c=m.indices[j+2];
    const s=Math.sqrt(random()), t=random();
    const blend=values=>values[a].map((x,k)=>(1-s)*x+s*((1-t)*values[b][k]+t*values[c][k]));
    const p=blend(m.p), n=blend(m.n), col=blend(m.c);
    const offset=12*i;
    for(let k=0;k<3;k++) bytes.writeUInt16LE(Math.round(65535*clamp((p[k]-bb.min[k])/(bb.max[k]-bb.min[k]))),offset+2*k);
    srgb.setRGB(col[0],col[1],col[2]);
    const packed=srgb.getHex(SRGBColorSpace);
    bytes[offset+6]=packed>>>16;
    bytes[offset+7]=(packed>>>8)&255;
    bytes[offset+8]=packed&255;
    bytes[offset+9]=partIndex;
    // Octahedral unit normal, stored as two signed normalized bytes.
    const l1=Math.abs(n[0])+Math.abs(n[1])+Math.abs(n[2])||1;
    let x=n[0]/l1, y=n[1]/l1;
    if(n[2]<0) [x,y]=[(1-Math.abs(y))*(x<0?-1:1),(1-Math.abs(x))*(y<0?-1:1)];
    bytes.writeInt8(Math.round(127*clamp(x,-1,1)),offset+10);
    bytes.writeInt8(Math.round(127*clamp(y,-1,1)),offset+11);
  }
  const tmp=Buffer.alloc(12);
  for(let i=POINT_COUNT-1;i>0;i--) {
    const j=Math.floor(random()*(i+1));
    bytes.copy(tmp,0,12*i,12*i+12);
    bytes.copy(bytes,12*i,12*j,12*j+12);
    tmp.copy(bytes,12*j);
  }
  return {bytes,bb};
}

const folder=resolve(destination);
await mkdir(folder,{recursive:true});
async function save(name,bytes,details='') {
  await writeFile(join(folder,name),bytes);
  console.log(`${name}  ${bytes.length.toLocaleString('en-US')} bytes${details}`);
}

const models=[];
for(const [id,parts] of Object.entries(catalog)) {
  const entry={id,glb:`${id}.glb`,lite:`${id}-lite.glb`,points:`${id}-points.bin`,
    height:1.62,orbit:{target:[0,.86,0],distance:2.68,azimuth:.18,polar:1.49,minDistance:.52,maxDistance:4.5},parts};
  for(const lite of [false,true]) {
    const meshes=build(id,lite);
    const count=meshes.reduce((n,m)=>n+m.indices.length/3,0);
    if(count>(lite?60_000:150_000)) throw new Error(`${id} exceeds triangle budget: ${count}`);
    await save(lite?entry.lite:entry.glb,glb(id,meshes),`  ${count.toLocaleString('en-US')} triangles`);
    if(!lite) {
      const {bytes,bb}=points(id,meshes);
      entry.pointsBounds=bb;
      entry.pointsCount=POINT_COUNT;
      await save(entry.points,bytes,`  ${POINT_COUNT.toLocaleString('en-US')} points`);
      for(const m of meshes) {
        const anchor=m.meta.hotspot;
        let closest=Infinity;
        for(const p of m.p) {
          const d=(p[0]-anchor[0])**2+(p[1]-anchor[1])**2+(p[2]-anchor[2])**2;
          if(d<closest) {
            closest=d;
            m.meta.hotspot=p.map(x=>Number(x.toFixed(5)));
          }
        }
      }
    }
  }
  models.push(entry);
}
await save('models.json',Buffer.from(JSON.stringify({version:1,models},null,2)+'\n','utf8'));
