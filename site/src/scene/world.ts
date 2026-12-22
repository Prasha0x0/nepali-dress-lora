// The director. One fixed canvas behind the page. The scroll position decides the place, the light, the camera,
// how far the reverse diffusion of the points is, and the woven band between two places.
import {
  AmbientLight, BackSide, Color, DirectionalLight, Fog, Group, HemisphereLight, Mesh, NeutralToneMapping,
  PCFShadowMap, PerspectiveCamera, PlaneGeometry, PMREMGenerator, Scene, ShaderMaterial, ShadowMaterial, SphereGeometry, SRGBColorSpace, TextureLoader,
  Vector2, Vector3, WebGLRenderer, type Texture, type WebGLRenderTarget,
} from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { artUrl, cloudUrl, depthUrl, model, modelUrl } from './assets';
import { Backdrop, preparePlate, type Plate } from './backdrop';
import { Dress } from './dress';
import { Flurry } from './flurry';
import { cloneRig, mixRig, PLACES, type Place } from './places';
import { ThreadCloud } from './points';
import { createHighland } from './props/highland';
import { createPlinth } from './props/plinth';
import { createTerrace } from './props/terrace';
import { createNewarWindow } from './props/window';
import type { DressId, LightRig, PlaceId, Tier } from './types';
import { WEAVE_HALF, WeaveTransition } from './weave';

const FOV = 28;
const TAN = Math.tan((FOV * Math.PI) / 360);
const clamp = (v: number, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const smooth = (a: number, b: number, v: number) => { const t = clamp((v - a) / (b - a)); return t * t * (3 - 2 * t); };
const damp = (dt: number, k: number) => 1 - Math.exp(-dt * k);

export type ActId = 'opening' | 'haku' | 'walk1' | 'gunyu' | 'walk2' | 'bakkhu';
export const ACTS: ActId[] = ['opening', 'haku', 'walk1', 'gunyu', 'walk2', 'bakkhu'];
/** The path has three legs. Each one loads as a whole. */
const LEGS: { places: PlaceId[]; dress: DressId }[] = [
  { places: ['courtyard'], dress: 'haku-patasi' },
  { places: ['trail', 'terraces'], dress: 'gunyu-cholo' },
  { places: ['pass', 'highland'], dress: 'bakkhu' },
];
const LEG_OF: Record<ActId, number> = { opening: 0, haku: 0, walk1: 1, gunyu: 1, walk2: 2, bakkhu: 2 };
const DRESS_OF: Partial<Record<ActId, DressId>> = { opening: 'haku-patasi', haku: 'haku-patasi', gunyu: 'gunyu-cholo', bakkhu: 'bakkhu' };
export const DRESSES: DressId[] = ['haku-patasi', 'gunyu-cholo', 'bakkhu'];

interface ActState { el: HTMLElement; enter: number; q: number; top: number; height: number }
interface View { yaw: number; yawTo: number; pitch: number; pitchTo: number; zoom: number; zoomTo: number; focus: Vector3; focusTo: Vector3 }
interface Slot {
  dress?: Dress; cloud?: ThreadCloud;
  dressJob?: Promise<void> | undefined; cloudJob?: Promise<void> | undefined;
  /** The dress of this slot is the light model. */
  lite: boolean;
  /** The dress was complete before its points came. It stays complete until the scroll has caught up. */
  whole: boolean;
  view: View; override: number | null; replay: number;
}
interface SetPiece { group: Group; update?(t: number, wind: number): void; dispose(): void }

export interface HotspotView { id: string; x: number; y: number; front: boolean }
export interface WorldEvents {
  frame?(dress: DressId, spots: HotspotView[], form: number, live: boolean, q: number): void;
  /** The model of this dress is there, so its controls work. */
  ready?(dress: DressId): void;
  /** The points of this dress are there, so it can form again. */
  points?(dress: DressId): void;
  /** This part of the path is on the canvas now, so its poster can go. */
  drawn?(act: HTMLElement): void;
  /** The frames are much too slow. Gives the next lower tier, or null to stay. */
  slower?(tier: Tier): Tier | null;
}

const newView = (): View => ({ yaw: 0.28, yawTo: 0.28, pitch: 0.05, pitchTo: 0.05, zoom: 1, zoomTo: 1, focus: new Vector3(0, 0.9, 0), focusTo: new Vector3(0, 0.9, 0) });

export class World {
  readonly renderer: WebGLRenderer;
  private readonly scene = new Scene();
  private readonly overlay = new Scene();
  private readonly camera = new PerspectiveCamera(FOV, 1, 0.08, 80);
  private readonly backdrop: Backdrop;
  private readonly flurry: Flurry;
  private readonly weave: WeaveTransition;
  private readonly hemi = new HemisphereLight();
  private readonly key = new DirectionalLight();
  private readonly rim = new DirectionalLight();
  private readonly fill = new AmbientLight();
  private readonly soft = new DirectionalLight();
  private readonly fog = new Fog('#000', 8, 30);
  private readonly rig: LightRig = cloneRig(PLACES.courtyard.light);
  private readonly veil = new Color();
  private readonly plates = new Map<PlaceId, Plate>();
  private readonly plateJobs = new Map<PlaceId, Promise<void>>();
  private readonly envs = new Map<PlaceId, WebGLRenderTarget>();
  private readonly pieces = new Map<PlaceId, SetPiece[]>();
  private readonly slots = new Map<DressId, Slot>();
  private readonly acts = new Map<ActId, ActState>();
  private readonly stageRect = new Map<DressId, { cx: number; cy: number; h: number }>();
  private readonly shadowCatcher: Mesh;
  private readonly contact: Mesh;
  private readonly pointer = new Vector2();
  private readonly pointerTo = new Vector2();
  private readonly gltf = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  private readonly tex = new TextureLoader();
  /** Tall screens get their own paintings. The first layout decides. */
  private readonly tall = innerWidth < innerHeight * 0.9;
  private window?: ReturnType<typeof createNewarWindow>;
  private w = 1;
  private h = 1;
  private dpr = 1;
  private time = 0;
  private last = 0;
  private raf = 0;
  private running = false;
  private dirty = 3;
  private slow = 0;
  private samples: number[] = [];
  private sampled = 0;
  private covered = false;
  private settle = 0;
  private readonly legJobs: (Promise<void> | undefined)[] = [];
  private readonly tries = [0, 0, 0];
  /** Ends all listeners and downloads of this world. */
  private readonly end = new AbortController();
  private readonly watcher = new ResizeObserver(() => this.resize());
  /** Shaders that the browser still prepares. The renderer must wait for them before it goes. */
  private readonly compiling = new Set<Promise<unknown>>();
  /** Until this time, slow frames say nothing: the scene prepares a new part. */
  private quiet = 0;
  private readonly shownActs = new Set<ActId>();
  private disposed = false;
  still = false;
  /** Stops the slow turn while the pointer is on a hotspot. */
  hold = false;
  private sway = 1;
  private readonly tmp = new Vector3();

  constructor(readonly host: HTMLElement, canvas: HTMLCanvasElement, gl: WebGL2RenderingContext, private tier: Tier, private readonly on: WorldEvents) {
    const r = (this.renderer = new WebGLRenderer({ canvas, context: gl, antialias: tier.antialias, alpha: false }));
    r.debug.checkShaderErrors = import.meta.env.DEV || new URLSearchParams(location.search).has('debug');
    r.autoClear = false;
    r.outputColorSpace = SRGBColorSpace;
    r.toneMapping = NeutralToneMapping;
    if (tier.shadows) { r.shadowMap.enabled = true; r.shadowMap.type = PCFShadowMap; }
    this.dpr = Math.min(devicePixelRatio || 1, tier.dpr);

    this.backdrop = new Backdrop(tier.detail);
    this.flurry = new Flurry([260, 700, 1400][tier.detail]!);
    this.weave = new WeaveTransition(tier.detail);
    this.overlay.add(this.weave.mesh);
    this.scene.fog = this.fog;
    this.scene.add(this.hemi, this.key, this.key.target, this.rim, this.rim.target, this.fill, this.soft, this.soft.target, this.flurry.object);
    this.key.target.position.set(0, 0.8, 0);
    this.rim.target.position.set(0, 1, 0);
    this.soft.position.set(-1.1, 1.9, 4);
    this.soft.target.position.set(0, 1.25, 0);
    if (tier.shadows) {
      this.key.castShadow = true;
      this.key.shadow.mapSize.set(1024, 1024);
      this.key.shadow.radius = 5;
      this.key.shadow.bias = -0.0006;
      this.key.shadow.normalBias = 0.012;
      const s = this.key.shadow.camera;
      s.left = -1.5; s.right = 1.5; s.top = 1.6; s.bottom = -1.5; s.near = 0.5; s.far = 9;
    }
    this.shadowCatcher = new Mesh(new PlaneGeometry(9, 9), tier.shadows ? new ShadowMaterial({ opacity: 0.34, color: '#0c0a16', fog: false }) : this.blobMaterial());
    this.shadowCatcher.rotation.x = -Math.PI / 2;
    this.shadowCatcher.position.y = 0.004;
    this.shadowCatcher.receiveShadow = true;
    this.scene.add(this.shadowCatcher);
    // The ground around the stone seat. It has the colour of the painted ground and fades into the painting.
    this.contact = new Mesh(new PlaneGeometry(11, 11), new ShaderMaterial({
      transparent: true, depthWrite: false, toneMapped: false,
      uniforms: { uA: { value: new Color() }, uB: { value: new Color() }, uS: { value: new Color() } },
      vertexShader: 'varying vec2 vP; void main(){ vP = position.xy; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: `varying vec2 vP; uniform vec3 uA, uB, uS;
        float h(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
        float n(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(h(i), h(i + vec2(1, 0)), f.x), mix(h(i + vec2(0, 1)), h(i + vec2(1, 1)), f.x), f.y); }
        void main() {
          float d = length(vP);
          float broad = n(vP * 1.3) * 0.6 + n(vP * 3.1) * 0.4, fine = n(vP * vec2(38.0, 13.0)) * 0.6 + n(vP * 61.0) * 0.4;
          vec3 c = mix(uA, uB, smoothstep(0.25, 0.75, broad * 0.75 + fine * 0.25));
          c *= 0.93 + 0.14 * fine;
          c = mix(c, uS, 0.62 * (1.0 - smoothstep(0.9, 1.75, d + 0.12 * broad)));
          float a = 1.0 - smoothstep(1.7, 4.6, d + (broad - 0.5) * 1.5);
          if (a < 0.004) discard;
          gl_FragColor = vec4(c, a);
        }`,
    }));
    this.contact.rotation.x = -Math.PI / 2;
    this.contact.renderOrder = -1;
    this.scene.add(this.contact);

    for (const id of DRESSES) this.slots.set(id, { lite: false, whole: false, view: newView(), override: null, replay: -1 });
    for (const id of ACTS) {
      const el = document.querySelector<HTMLElement>(`[data-act="${id}"]`);
      if (el) this.acts.set(id, { el, enter: 0, q: 0, top: 0, height: 1 });
    }
    this.resize();
    const { signal } = this.end;
    this.watcher.observe(document.body);
    addEventListener('resize', () => this.resize(), { signal });
    addEventListener('scroll', () => { this.wake(); this.jump(); }, { passive: true, signal });
    addEventListener('pointermove', (e) => {
      if (e.pointerType === 'touch') return;
      this.pointerTo.set((e.clientX / this.w) * 2 - 1, (e.clientY / this.h) * 2 - 1);
      this.wake();
    }, { passive: true, signal });
    document.addEventListener('visibilitychange', () => { this.settled(); if (document.hidden) this.stop(); else this.wake(); }, { signal });
  }

  private blobMaterial(): ShaderMaterial {
    return new ShaderMaterial({
      transparent: true, depthWrite: false, toneMapped: false, uniforms: { uA: { value: 1 } },
      vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: 'varying vec2 vUv; uniform float uA; void main(){ float d = length((vUv - 0.5) * vec2(9.0, 11.0)); gl_FragColor = vec4(0.05, 0.04, 0.09, 0.5 * uA * (1.0 - smoothstep(0.1, 0.95, d))); }',
    });
  }

  // ---------- loading

  /** Call this after each wait: the world can end while a download or a shader is on its way. */
  private alive(): void { if (this.disposed) throw new Error('The scene has ended'); }

  private async grab(url: string): Promise<ArrayBuffer> {
    const r = await fetch(url, { signal: this.end.signal });
    if (!r.ok) throw new Error(`${url}: ${r.status}`);
    return r.arrayBuffer();
  }

  /** Work for the graphics card waits until the page is visible. */
  private async prepare(): Promise<void> {
    await this.when(() => !document.hidden);
    this.alive();
    this.settled(1500);
  }

  private async compile(dress: Dress): Promise<void> {
    const job = this.renderer.compileAsync(dress.object, this.camera, this.scene);
    this.compiling.add(job);
    try { await job; } finally { this.compiling.delete(job); }
    this.settled(1500);
  }

  private loadPlate(id: PlaceId): Promise<void> {
    let job = this.plateJobs.get(id);
    if (!job) {
      job = (async () => {
        const small = this.tier.id === 'low' || (this.w < 700 && this.dpr * this.h < 1500);
        const [map, depth] = await Promise.all([this.tex.loadAsync(artUrl(id, small, this.tall)), this.tex.loadAsync(depthUrl(id, this.tall))]);
        await this.prepare();
        this.plates.set(id, preparePlate(map, depth, Math.min(4, this.renderer.capabilities.getMaxAnisotropy())));
        this.renderer.initTexture(map);
        this.buildPiece(id);
        this.env(id);
        this.wake();
      })();
      this.plateJobs.set(id, job);
      job.catch(() => this.plateJobs.delete(id));
    }
    return job;
  }

  private buildPiece(id: PlaceId): void {
    const d = this.tier.detail;
    const list: SetPiece[] = [];
    if (id === 'courtyard') {
      this.window = createNewarWindow({ detail: d });
      list.push({ group: this.window.group, dispose: () => this.window?.dispose() }, createPlinth('brick', { detail: d }));
    } else if (id === 'terraces') list.push(createPlinth('earth', { detail: d }), createTerrace({ detail: d }));
    else if (id === 'highland') list.push(createPlinth('snow', { detail: d }), createHighland({ detail: d }));
    for (const p of list) { p.group.visible = false; this.scene.add(p.group); }
    this.pieces.set(id, list);
  }

  /** A small light room for reflections, made from the light of the place. */
  private env(id: PlaceId): WebGLRenderTarget {
    let e = this.envs.get(id);
    if (e) return e;
    const l = PLACES[id].light;
    const s = new Scene();
    const m = new ShaderMaterial({
      side: BackSide,
      uniforms: { a: { value: l.sky }, b: { value: l.ground }, k: { value: l.key }, d: { value: l.keyFrom.clone().normalize() }, r: { value: l.rim }, f: { value: l.rimFrom.clone().normalize() } },
      vertexShader: 'varying vec3 p; void main(){ p = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: 'varying vec3 p; uniform vec3 a, b, k, d, r, f; void main(){ vec3 n = normalize(p); vec3 c = mix(b * 0.5, a, smoothstep(-0.25, 0.5, n.y)); c += k * 9.0 * pow(max(dot(n, d), 0.0), 40.0); c += r * 5.0 * pow(max(dot(n, f), 0.0), 30.0); gl_FragColor = vec4(c, 1.0); }',
    });
    const ball = new Mesh(new SphereGeometry(5, 32, 24), m);
    s.add(ball);
    const gen = new PMREMGenerator(this.renderer);
    e = gen.fromScene(s, 0.02);
    gen.dispose();
    ball.geometry.dispose();
    m.dispose();
    this.envs.set(id, e);
    return e;
  }

  /** Downloads one model and prepares it. The caller puts it in its place. */
  private async makeDress(id: DressId, lite: boolean): Promise<Dress> {
    const m = model(id);
    const file = await this.grab(modelUrl(m, lite));
    await this.prepare();
    const g = await this.gltf.parseAsync(file, '');
    this.alive();
    const dress = new Dress(m, g.scene, this.tier.shadows);
    dress.setReveal(1);
    dress.object.visible = false;
    this.scene.add(dress.object);
    try {
      await this.compile(dress);
      this.alive();
    } catch (e) {
      this.scene.remove(dress.object);
      dress.dispose();
      throw e;
    }
    return dress;
  }

  private loadDress(id: DressId): Promise<void> {
    const slot = this.slots.get(id)!;
    if (!slot.dressJob) {
      const lite = this.tier.lite;
      slot.dressJob = this.makeDress(id, lite).then((dress) => {
        slot.dress = dress;
        slot.lite = lite;
        this.wake();
        this.on.ready?.(id);
        // The device can have needed a lower tier in the meantime.
        if (this.tier.lite && !lite) void this.lighten(id);
      });
      slot.dressJob.catch(() => { slot.dressJob = undefined; });
    }
    return slot.dressJob;
  }

  /** The points come on their own. The dress also works without them. */
  private loadCloud(id: DressId): Promise<void> {
    const slot = this.slots.get(id)!;
    if (!slot.cloudJob) {
      slot.cloudJob = this.grab(cloudUrl(id, this.tier.lite)).then((file) => {
        this.alive();
        slot.cloud = new ThreadCloud(file, this.tier.points);
        this.scene.add(slot.cloud.object);
        this.wake();
        this.on.points?.(id);
      });
      slot.cloudJob.catch(() => { slot.cloudJob = undefined; });
    }
    return slot.cloudJob;
  }

  /** Shows the place that is on the screen first. The others load after it, when the visitor starts to walk. */
  async begin(): Promise<void> {
    this.measure();
    await this.uncovered();
    const first = LEG_OF[this.current()];
    for (let round = 1; ; round++) {
      try { await this.loadPlate(LEGS[first]!.places[0]!); break; } catch (e) {
        this.alive();
        if (round === 3) throw e;
        await new Promise((done) => setTimeout(done, 1200 * round));
        this.alive();
      }
    }
    this.wake();
    void (async () => {
      await this.loadLeg(first);
      await this.walked();
      for (let left = LEGS.map((_, i) => i).filter((i) => i !== first); left.length;) {
        await this.uncovered();
        await this.when(() => !document.hidden);
        const at = LEG_OF[this.current()];
        // The place on the screen comes first, then the places after it.
        const next = left.find((i) => i >= at) ?? left[0]!;
        left = left.filter((i) => i !== next);
        await this.loadLeg(next);
      }
    })();
  }

  /** One leg of the path: its paintings, then its dress. A second call gives the same job, or a new one after a failure. */
  private loadLeg(i: number): Promise<void> {
    return (this.legJobs[i] ??= (async () => {
      const { places, dress } = LEGS[i]!;
      try {
        await Promise.all(places.map((p) => this.loadPlate(p)));
        this.loadCloud(dress).catch(() => this.again(i));
        await this.loadDress(dress);
      } catch (e) {
        // The poster stays for this place.
        if (import.meta.env.DEV) console.warn(e);
        this.again(i);
      }
    })());
  }

  /** A part of this leg did not come. Try again later, but not for ever. */
  private again(i: number): void {
    if (this.disposed || ++this.tries[i]! > 4) return;
    setTimeout(() => {
      this.legJobs[i] = undefined;
      if (!this.disposed) void this.loadLeg(i);
    }, 2500 * this.tries[i]!);
  }

  /** A visitor who jumps to a far place does not wait for the places before it. */
  private jump(): void {
    clearTimeout(this.settle);
    this.settle = window.setTimeout(() => {
      this.measure();
      if (!this.disposed && !this.covered && scrollY > this.h * 0.2) void this.loadLeg(LEG_OF[this.current()]);
    }, 180);
  }

  /** Is everything there that this part of the path shows? Until then, its poster stays. */
  private drawn(id: ActId): boolean {
    const plate = (p: PlaceId) => this.plates.has(p);
    if (id === 'opening') return plate('courtyard');
    if (id === 'walk1') return plate('trail');
    if (id === 'walk2') return plate('pass');
    const { places, dress } = LEGS[LEG_OF[id]]!;
    return places.every(plate) && !!this.slots.get(dress)!.dress;
  }

  /** Waits for the scroll or for the page to show. After the end of the world it never resolves. */
  private when(test: () => boolean): Promise<void> {
    if (test()) return Promise.resolve();
    return new Promise((done) => {
      const found = new AbortController();
      const look = () => {
        if (this.disposed) found.abort();
        else if (test()) { found.abort(); done(); }
      };
      addEventListener('scroll', look, { passive: true, signal: found.signal });
      document.addEventListener('visibilitychange', look, { signal: found.signal });
    });
  }

  /** Resolves when the visitor starts to walk. Before that, only the first dress loads. */
  private walked(): Promise<void> { return this.when(() => scrollY >= this.h * 0.2); }

  /** Resolves when the path is on the screen. The text below it needs no 3D. */
  private uncovered(): Promise<void> { return this.when(() => { this.measure(); return !this.covered; }); }

  // ---------- layout and scroll

  resize(): void {
    if (this.disposed) return;
    this.settled();
    this.w = innerWidth;
    this.h = this.host.clientHeight || innerHeight;
    this.renderer.setPixelRatio(this.dpr);
    this.renderer.setSize(this.w, this.h, false);
    for (const s of this.acts.values()) {
      const r = s.el.getBoundingClientRect();
      s.top = r.top + scrollY;
      s.height = r.height;
    }
    for (const id of DRESSES) {
      const el = document.querySelector<HTMLElement>(`[data-stage="${id}"]`);
      const pin = el?.closest<HTMLElement>('[data-pin]');
      if (!el || !pin) continue;
      const a = el.getBoundingClientRect(), b = pin.getBoundingClientRect();
      this.stageRect.set(id, { cx: a.left - b.left + a.width / 2, cy: a.top - b.top + a.height / 2, h: a.height });
    }
    this.wake();
  }

  private measure(): void {
    const y = scrollY;
    for (const s of this.acts.values()) {
      s.enter = clamp((y + this.h - s.top) / this.h);
      s.q = clamp((y - s.top) / Math.max(1, s.height - this.h));
    }
    const last = this.acts.get('bakkhu');
    this.covered = !!last && y > last.top + last.height + 4;
  }

  current(): ActId {
    let now: ActId = 'opening';
    for (const id of ACTS) if ((this.acts.get(id)?.enter ?? 0) >= 0.5) now = id;
    return now;
  }

  // ---------- controls

  view(id: DressId): View { return this.slots.get(id)!.view; }
  dress(id: DressId): Dress | undefined { return this.slots.get(id)?.dress; }

  turn(id: DressId, yaw: number, pitch = 0): void {
    const v = this.view(id);
    v.yawTo += yaw;
    v.pitchTo = clamp(v.pitchTo + pitch, -0.12, 0.62);
    this.wake();
  }

  zoom(id: DressId, by: number): void {
    const v = this.view(id);
    v.zoomTo = clamp(v.zoomTo * by, 1, 4.2);
    if (v.zoomTo < 1.02) v.focusTo.set(0, this.middle(id), 0);
    this.wake();
  }

  private middle(id: DressId): number { return model(id).height * 0.5; }

  focus(id: DressId, part: string | null): void {
    const v = this.view(id);
    const d = this.dress(id);
    d?.select(part);
    const p = model(id).parts.find((x) => x.id === part);
    if (!p) { v.focusTo.set(0, this.middle(id), 0); v.zoomTo = 1; this.wake(); return; }
    const az = p.view?.azimuth ?? Math.atan2(p.hotspot[0], p.hotspot[2]);
    const turns = Math.round((v.yawTo + az) / (Math.PI * 2));
    v.yawTo = -az + turns * Math.PI * 2;
    v.zoomTo = clamp(p.view?.distance ? 3.2 / p.view.distance : 2, 1.25, 3.4);
    v.focusTo.set(p.hotspot[0] * 0.35, p.hotspot[1], 0);
    this.wake();
  }

  reset(id: DressId): void {
    const v = this.view(id);
    const n = newView();
    v.yawTo = n.yaw + Math.round((v.yawTo - n.yaw) / (Math.PI * 2)) * Math.PI * 2;
    v.pitchTo = n.pitch; v.zoomTo = 1; v.focusTo.set(0, this.middle(id), 0);
    this.dress(id)?.select(null);
    this.dress(id)?.isolate(false);
    this.dress(id)?.pull(0);
    this.wake();
  }

  /** null gives the control back to the scroll. */
  form(id: DressId, v: number | null): void { const s = this.slots.get(id)!; s.override = v; s.replay = -1; if (v !== null && s.cloud) s.whole = false; this.wake(); }
  replay(id: DressId): void {
    const s = this.slots.get(id)!;
    // Without motion or without points there is nothing to play.
    if (this.still || !s.cloud) return;
    s.whole = false; s.override = 0; s.replay = 0;
    this.wake();
  }

  pick(id: DressId, x: number, y: number): string | null {
    return this.dress(id)?.pick(new Vector2((x / this.w) * 2 - 1, 1 - (y / this.h) * 2), this.camera) ?? null;
  }

  setStill(on: boolean): void {
    this.still = on;
    if (on) for (const s of this.slots.values()) if (s.replay >= 0) { s.replay = -1; s.override = null; }
    this.wake();
  }

  // ---------- frame

  wake(): void {
    this.dirty = 3;
    if (!this.running && !document.hidden && !this.disposed) {
      this.running = true;
      this.last = 0;
      this.raf = requestAnimationFrame(this.frame);
    }
  }

  private stop(): void { this.running = false; cancelAnimationFrame(this.raf); }

  private readonly frame = (now: number): void => {
    if (!this.running) return;
    this.raf = requestAnimationFrame(this.frame);
    if (this.last && now - this.last < 1000 / this.tier.fps - 3) return;
    const dt = this.last ? Math.min((now - this.last) / 1000, 0.1) : 0.016;
    if (this.last) this.adapt(now - this.last);
    this.last = now;
    this.measure();
    // Without a painting there is nothing to draw. Its arrival wakes the loop.
    if (this.covered || !this.plates.size) { this.stop(); return; }
    if (!this.still) this.time += dt;
    const busy = this.draw(dt);
    if (this.still) {
      this.dirty = busy ? 3 : this.dirty - 1;
      if (this.dirty <= 0) this.stop();
    }
  };

  /** Forget the measured frames, and measure again after this time. */
  private settled(ms = 600): void {
    this.samples = [];
    this.sampled = 0;
    this.slow = 0;
    this.quiet = Math.max(this.quiet, performance.now() + ms);
  }

  /** Very slow frames: go to the next lower tier. Slow frames: lower the resolution, then stop the shadows. */
  private adapt(ms: number): void {
    // A covered window gets about one frame in a second. That says nothing about the device.
    if (ms > 900 || performance.now() < this.quiet) return;
    this.samples.push(ms);
    this.sampled += ms;
    if (this.samples.length < 45 && (this.sampled < 3000 || this.samples.length < 6)) return;
    this.samples.sort((a, b) => a - b);
    const mid = this.samples[this.samples.length >> 1]!;
    this.samples = [];
    this.sampled = 0;
    if (mid < 1000 / this.tier.fps + 9) { this.slow = 0; return; }
    // One slow series can have another reason. Two in a row are the device.
    if (++this.slow < 2) return;
    this.slow = 0;
    const next = mid > 40 ? this.on.slower?.(this.tier) : null;
    if (next) { this.stepDown(next); return; }
    if (this.dpr > 0.75) { this.dpr = Math.max(0.7, this.dpr * 0.8); this.resize(); }
    else if (this.key.castShadow) { this.key.castShadow = false; this.key.shadow.dispose(); this.shadowCatcher.visible = false; }
  }

  private stepDown(tier: Tier): void {
    this.tier = tier;
    this.dpr = Math.max(0.7, Math.min(tier.dpr, this.dpr * 0.85));
    if (!tier.shadows && !(this.shadowCatcher.material instanceof ShaderMaterial)) {
      this.key.castShadow = false;
      this.key.shadow.dispose();
      (this.shadowCatcher.material as ShadowMaterial).dispose();
      this.shadowCatcher.material = this.blobMaterial();
    }
    for (const [id, slot] of this.slots) {
      slot.cloud?.limit(tier.points);
      if (tier.lite && slot.dress && !slot.lite) void this.lighten(id);
    }
    this.resize();
  }

  /** Puts the light model in the place of the full one. */
  private async lighten(id: DressId): Promise<void> {
    const slot = this.slots.get(id)!, old = slot.dress;
    if (!old || slot.lite) return;
    slot.lite = true;
    let dress: Dress;
    // If the light model does not come, the full one stays.
    try { dress = await this.makeDress(id, true); } catch { slot.lite = false; return; }
    dress.adopt(old);
    slot.dress = dress;
    this.scene.remove(old.object);
    old.dispose();
    this.wake();
  }

  /** Draw one frame now, for screenshots and tests. */
  snapshot(): void { this.measure(); this.draw(10); }

  private draw(dt: number): boolean {
    const r = this.renderer;
    const A = (id: ActId) => this.acts.get(id) ?? { enter: 0, q: 0 };
    const still = this.still;

    // Which place, and how far into the change.
    const weave1 = A('walk1').enter, mist1 = A('gunyu').enter, weave2 = A('walk2').enter, mist2 = A('bakkhu').enter;
    // The woven band goes up with the page. The old place stays above it, and the next place (after) shows below it.
    let from: PlaceId = 'courtyard', to: PlaceId | null = null, mix = 0, weave = 0, after: PlaceId = 'trail', act: ActId = 'opening';
    if (weave1 < 1) { act = A('haku').enter > 0.5 ? 'haku' : 'opening'; weave = weave1; }
    else if (weave2 < 1) {
      from = 'trail'; act = mist1 > 0.5 ? 'gunyu' : 'walk1'; weave = weave2; after = 'pass';
      if (mist1 > 0) { to = 'terraces'; mix = mist1; }
    } else {
      from = 'pass'; act = mist2 > 0.5 ? 'bakkhu' : 'walk2';
      if (mist2 > 0) { to = 'highland'; mix = mist2; }
    }
    if (still) mix = mix > 0.5 ? 1 : 0;
    if (mix >= 1 && to) { from = to; to = null; mix = 0; }
    const near: PlaceId = to && mix > 0.5 ? to : from;
    const pf = PLACES[from], pt = to ? PLACES[to] : pf;
    const plateA = this.plates.get(from) ?? this.plates.get('courtyard') ?? [...this.plates.values()][0];
    if (!plateA) return false;
    const plateB = to ? this.plates.get(to) : undefined;

    mixRig(pf.light, pt.light, to ? mix : 0, this.rig);
    this.fog.color.lerpColors(pf.fog, pt.fog, to ? mix : 0);
    const l = this.rig;
    this.hemi.color.copy(l.sky); this.hemi.groundColor.copy(l.ground); this.hemi.intensity = l.hemi;
    this.key.color.copy(l.key); this.key.position.copy(l.keyFrom); this.key.intensity = l.keyPower;
    this.rim.color.copy(l.rim); this.rim.position.copy(l.rimFrom); this.rim.intensity = l.rimPower;
    this.fill.color.copy(l.fill); this.fill.intensity = l.fillPower;
    this.soft.color.copy(l.soft); this.soft.intensity = l.softPower;
    this.scene.environment = this.env(near).texture;
    this.scene.environmentIntensity = l.env;
    r.toneMappingExposure = l.exposure;

    // Which dress is on the path now.
    const id: DressId = act === 'opening' || act === 'haku' ? 'haku-patasi' : act === 'walk1' || act === 'gunyu' ? 'gunyu-cholo' : 'bakkhu';
    const onStage = !!DRESS_OF[act] || (to !== null && mix > 0.2);
    const slot = this.slots.get(id)!;
    const v = slot.view;
    const rect = this.stageRect.get(id) ?? { cx: this.w / 2, cy: this.h / 2, h: this.h };

    // Formation: 0 is noise, 1 is the finished dress.
    let form: number;
    if (id === 'haku-patasi') form = act === 'haku' ? 1 : smooth(0.1, 0.94, A('opening').q) * 0.98 + (A('opening').q > 0.94 ? 0.02 : 0);
    else form = clamp(A(id === 'gunyu-cholo' ? 'gunyu' : 'bakkhu').q / 0.4);
    if (still) form = 1;
    if (slot.override !== null) {
      if (slot.replay >= 0) {
        slot.replay += dt / 8.5;
        slot.override = clamp(slot.replay);
        if (slot.replay >= 1) { slot.override = null; slot.replay = -1; }
      }
      if (slot.override !== null) form = slot.override;
    }
    // The points can be late or missing. Then the finished dress shows, and it stays until the scroll has caught up.
    // At the start of the opening the points have a moment to come.
    const early = act === 'opening' && A('opening').q < 0.3 && !!slot.cloudJob;
    for (const s of this.slots.values()) if (s !== slot || !onStage) s.whole = false;
    if (onStage && slot.dress && !slot.cloud && !early) slot.whole = true;
    else if (slot.whole && slot.cloud && form >= 0.98) slot.whole = false;
    if (slot.whole) form = 1;
    else if (!slot.cloud) form = 0;

    // Camera.
    const k = still ? 1 : damp(dt, 5.5);
    v.yaw += (v.yawTo - v.yaw) * k; v.pitch += (v.pitchTo - v.pitch) * k; v.zoom += (v.zoomTo - v.zoom) * k; v.focus.lerp(v.focusTo, k);
    this.pointer.lerp(this.pointerTo, still ? 1 : damp(dt, 2.6));
    const H = model(id).height;
    const fit = clamp((rect.h * 0.88) / this.h, 0.2, 1);
    const base = (H * 0.54) / TAN / fit;
    const arrive = act === 'opening' && !still ? smooth(0, 0.62, A('opening').q) : 1;
    const settle = act === 'opening' && !still ? smooth(0.5, 0.98, A('opening').q) : 1;
    const windowZ = base + 1.15;
    const aspect = this.w / this.h;
    const lead = Math.max(6.6, 2.2 / 0.8 / (2 * TAN * aspect)) + 1.15;
    // Each new place opens wide, then the camera comes near while the dress forms.
    const wide = still || (act !== 'gunyu' && act !== 'bakkhu' && !to) ? 0 : 1 - smooth(0.02, 0.4, A(id === 'gunyu-cholo' ? 'gunyu' : 'bakkhu').q);
    const dist = (base / v.zoom) * (1 + 0.6 * wide) + (1 - arrive) * lead;
    const px = still ? 0 : this.pointer.x, py = still ? 0 : this.pointer.y;
    const walkPush = act === 'walk1' ? A('walk1').q : act === 'walk2' ? A('walk2').q : 0;
    const fy = v.focus.y + (1 - arrive) * 0.35;
    this.camera.position.set(v.focus.x + px * 0.1, Math.max(0.1, fy + Math.sin(v.pitch) * dist - py * 0.05), v.focus.z + Math.cos(v.pitch) * dist);
    this.camera.lookAt(v.focus.x, fy, v.focus.z);
    const dx = (rect.cx - this.w / 2) * settle, dy = (rect.cy - this.h / 2) * settle;
    this.camera.aspect = aspect;
    this.camera.setViewOffset(this.w, this.h, -dx, -dy, this.w, this.h);
    this.camera.updateProjectionMatrix();
    this.camera.updateMatrixWorld();
    this.fog.near = dist + 2.2; this.fog.far = dist + 26;

    // The painting: a slow walk forward, and parallax with the pointer.
    const go = act === 'opening' ? arrive * 0.55 : act === 'walk1' || act === 'walk2' ? walkPush * 1.5 : 0.55;
    this.backdrop.fit(this.w, this.h, dy * 0.85, plateA.aspect);
    this.backdrop.camera.position.set(px * 0.12 + Math.sin(this.time * 0.05) * (still ? 0 : 0.05), 0.06 * v.pitch - py * 0.05, -go - (v.zoom - 1) * 0.12);

    const px2 = (this.h * this.dpr) / (2 * TAN);
    const wind = Math.sin(this.time * 0.37) * 0.5 + Math.sin(this.time * 0.83) * 0.3;

    // Things of the place.
    for (const [pid, list] of this.pieces) for (const p of list) { p.group.visible = pid === near && (pid !== 'courtyard' || act === 'opening' || act === 'haku'); if (p.group.visible) p.update?.(this.time, wind); }
    if (this.window) {
      this.window.group.position.z = windowZ;
      this.window.group.visible = act === 'opening' && arrive < 0.995 && !still;
      if (this.window.group.visible) this.window.update(this.time);
    }

    const cm = (this.contact.material as ShaderMaterial).uniforms;
    const snowy = near === 'highland';
    this.contact.visible = snowy || near === 'terraces';
    this.contact.position.y = -0.112;
    (cm.uA!.value as Color).set(snowy ? '#b9cdf0' : '#7f9a45').convertLinearToSRGB();
    (cm.uB!.value as Color).set(snowy ? '#8fabe0' : '#a99a5c').convertLinearToSRGB();
    (cm.uS!.value as Color).set(snowy ? '#2c4583' : '#33401d').convertLinearToSRGB();

    // Dress and points.
    this.sway += ((this.hold ? 0 : 1) - this.sway) * damp(dt, 3);
    let busy = false;
    for (const [did, s] of this.slots) {
      const mine = did === id && onStage;
      const shown = mine ? (s.dress ? smooth(0.8, 0.98, form) : 0) : 0;
      if (s.dress) {
        s.dress.setReveal(shown);
        if (mine) {
          s.dress.turntable.rotation.y = v.yaw + (still ? 0 : (Math.sin(this.time * 0.22) * 0.05 + px * 0.05) * this.sway);
          s.dress.object.updateMatrixWorld(true);
          busy = s.dress.update(dt, still) || busy;
        }
      }
      if (s.cloud) {
        const fade = mine ? (s.dress ? 1 - smooth(0.9, 0.995, form) : 1) : 0;
        const appear = act === 'opening' || did === 'haku-patasi' ? 1 : smooth(0.35, 1, to ? mix : 1);
        s.cloud.object.rotation.y = v.yaw * smooth(0.5, 0.9, form);
        s.cloud.set(clamp(form / 0.86), fade * appear, this.time, px2, act === 'opening' ? 1.5 : 1.1, wind);
      }
    }
    this.shadowCatcher.visible = onStage && form > 0.6 && (this.key.castShadow || !this.tier.shadows);
    const sm = this.shadowCatcher.material;
    if (sm instanceof ShaderMaterial) sm.uniforms.uA!.value = smooth(0.6, 1, form);
    else (sm as ShadowMaterial).opacity = 0.36 * smooth(0.7, 1, form);

    const start = act === 'walk1' || act === 'walk2' ? smooth(0, 0.2, walkPush) : 1;
    const snow = start * (pf.snow + (pt.snow - pf.snow) * (to ? mix : 0)), motes = start * (pf.motes + (pt.motes - pf.motes) * (to ? mix : 0));
    this.flurry.set(this.time, px2, snow, motes, dist + 3);

    // The courtyard starts dark. The lamps come up as the dress forms.
    const dim = act === 'opening' ? 0.5 + 0.5 * smooth(0.15, 0.95, still ? 1 : A('opening').q) : 1;
    this.veil.copy(this.fog.color);
    r.setClearColor(this.fog.color, 1);
    r.clear();
    this.backdrop.render(r, this.time, [pf, plateA], to && plateB ? [pt, plateB] : null, mix, 0, this.veil, dim);
    r.render(this.scene, this.camera);
    if (weave > 0) {
      const edge = weave * (1 + 2 * WEAVE_HALF) - WEAVE_HALF;
      const plateC = this.plates.get(after);
      if (edge > 0 && plateC) {
        // The next painting stands exactly as it does at the start of its own act.
        const next: DressId = after === 'trail' ? 'gunyu-cholo' : 'bakkhu';
        const at = this.stageRect.get(next), nv = this.slots.get(next)!.view;
        this.backdrop.fit(this.w, this.h, at ? (at.cy - this.h / 2) * 0.85 : 0, plateC.aspect);
        this.backdrop.camera.position.z = -(nv.zoom - 1) * 0.12;
        r.setScissor(0, 0, this.w, Math.ceil(Math.min(1, edge) * this.h));
        r.setScissorTest(true);
        r.clearDepth();
        this.backdrop.render(r, this.time, [PLACES[after], plateC], null, 0, 0, this.veil, 1);
        r.setScissorTest(false);
      }
      // The warp is the cloth of the dress that we leave. The weft is the cloth of the dress that comes.
      const left = after === 'trail' ? PLACES.courtyard : PLACES.terraces, comes = after === 'trail' ? PLACES.terraces : PLACES.highland;
      this.weave.set(edge, left.thread[0], comes.thread[1], PLACES.terraces.thread[2], aspect, still ? 0 : this.time);
      r.clearDepth();
      r.render(this.overlay, this.camera);
    }

    // Report to the page.
    for (const [aid, s] of this.acts) {
      if (this.shownActs.has(aid) || !this.drawn(aid)) continue;
      this.shownActs.add(aid);
      this.on.drawn?.(s.el);
    }
    const spots: HotspotView[] = [];
    if (slot.dress && onStage) {
      for (const s of slot.dress.slots) {
        const front = slot.dress.hotspot(s, this.camera, this.tmp);
        const p = this.tmp.project(this.camera);
        spots.push({ id: s.part.id, x: ((p.x + 1) / 2) * this.w, y: ((1 - p.y) / 2) * this.h, front });
      }
    }
    this.on.frame?.(id, spots, form, onStage && form > 0.97 && weave === 0, id === 'haku-patasi' ? (act === 'haku' ? A('haku').q : 0) : A(id === 'gunyu-cholo' ? 'gunyu' : 'bakkhu').q);
    const moving = Math.abs(v.yawTo - v.yaw) + Math.abs(v.zoomTo - v.zoom) + v.focus.distanceTo(v.focusTo) > 0.002;
    return busy || moving;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.stop();
    clearTimeout(this.settle);
    this.end.abort();
    this.watcher.disconnect();
    for (const s of this.slots.values()) { s.dress?.dispose(); s.cloud?.dispose(); }
    for (const l of this.pieces.values()) for (const p of l) p.dispose();
    for (const e of this.envs.values()) e.dispose();
    for (const p of this.plates.values()) { p.map.dispose(); p.depth.dispose(); }
    for (const mesh of [this.shadowCatcher, this.contact]) {
      mesh.geometry.dispose();
      (mesh.material as ShaderMaterial).dispose();
    }
    this.key.shadow.dispose();
    this.backdrop.dispose(); this.flurry.dispose(); this.weave.dispose();
    // three.js still asks for the shaders that it prepares, so the renderer goes last.
    void Promise.allSettled([...this.compiling]).then(() => {
      this.renderer.dispose();
      const gl = this.renderer.getContext();
      if (!gl.isContextLost()) gl.getExtension('WEBGL_lose_context')?.loseContext();
    });
  }
}
export type { Texture, Place };
