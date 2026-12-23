// The director. One fixed canvas behind the page. The scroll position decides the place, the light, the camera,
// how far the reverse diffusion of the points is, and the woven band between two places.
import {
  AmbientLight, BackSide, Color, DirectionalLight, Fog, Group, HemisphereLight, Mesh, NeutralToneMapping,
  PCFShadowMap, PerspectiveCamera, PlaneGeometry, PMREMGenerator, Scene, ShaderMaterial, ShadowMaterial, SphereGeometry, SRGBColorSpace, TextureLoader,
  Texture, Vector2, Vector3, WebGLRenderer, type Object3D, type WebGLRenderTarget,
} from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { artUrl, cloudUrl, depthUrl, model, modelUrl, stepUrls } from './assets';
import { acquire, Backdrop, preparePlate, release, type Plate } from './backdrop';
import { Dress } from './dress';
import { Flurry } from './flurry';
import { cloneRig, mixRig, PLACES, type Place } from './places';
import { ThreadCloud } from './points';
import { createHighland } from './props/highland';
import { createPlinth } from './props/plinth';
import { revealable } from './props/reveal';
import { createTerrace } from './props/terrace';
import { createNewarWindow } from './props/window';
import { Cloths } from './cloths';
import { wordRoom, type FilmFrame, type FilmShot } from './film-timeline';
import { judge, learn, median, newPace } from './pace';
import { newShot, type Shot } from './shot';
import { Strands } from './strands';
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
/** Long threads for each level of detail. */
const STRANDS = [60, 100, 130];
export const DRESSES: DressId[] = ['haku-patasi', 'gunyu-cholo', 'bakkhu'];

/** The place that each scene of the film leaves, for the colours of the woven band. */
const SCENE_PLACE: PlaceId[] = ['courtyard', 'terraces', 'highland', 'courtyard'];
const paint3 = (a: string, b: string, c: string) => [a, b, c].map((h) => new Color(h).convertLinearToSRGB()) as [Color, Color, Color];
const SNOW = paint3('#b9cdf0', '#8fabe0', '#2c4583'), GRASS = paint3('#7f9a45', '#a99a5c', '#33401d');
const three = (a: string, b: string, c: string): [Color, Color, Color] => [new Color(a), new Color(b), new Color(c)];
/** Colours of the long threads: from the cloth, the border and the ornaments of each dress. */
const YARN: Record<DressId, [Color, Color, Color]> = {
  'haku-patasi': three('#c2362a', '#f3e6d0', '#d9a441'),
  'gunyu-cholo': three('#b3241d', '#f2c230', '#5f8a3a'),
  bakkhu: three('#3f62ad', '#e7e2d2', '#d08a3c'),
};

/** The film decides its own time. The world asks for each picture. */
export interface FilmSource {
  frame(dt: number): FilmFrame;
  readonly playing: boolean;
  /** The picture is on the canvas. */
  drawn(): void;
  /** Where the named part of the dress and the names under the cloths are on the screen, as x and y in CSS pixels. */
  readonly spots: Float32Array;
}
/** A download that does not end must not hold the others for ever. */
const DEADLINE = 45_000;

interface ActState { el: HTMLElement; enter: number; q: number; top: number; height: number }
interface View { yaw: number; yawTo: number; pitch: number; pitchTo: number; zoom: number; zoomTo: number; focus: Vector3; focusTo: Vector3 }
interface Slot {
  dress?: Dress; cloud?: ThreadCloud;
  dressJob?: Promise<void> | undefined; cloudJob?: Promise<void> | undefined;
  /** The points come from the small file, and better ones wait for a moment when nobody sees the change. */
  smallCloud: boolean;
  /** The points fade in after their file has come. */
  fresh: number; nextCloud?: ThreadCloud | undefined;
  /** The dress of this slot is the light model. */
  lite: boolean;
  /** The dress was complete before its points came. It stays complete until the scroll has caught up. */
  whole: boolean;
  view: View; override: number | null; replay: number;
}
interface SetPiece { group: Group; amount?: { value: number }; update?(t: number, wind: number): void; dispose(): void }

export interface HotspotView { id: string; x: number; y: number; front: boolean }
export interface WorldEvents {
  frame?(dress: DressId, spots: HotspotView[], form: number, live: boolean, q: number, opening: number): void;
  /** The model of this dress is there, so its controls work. */
  ready?(dress: DressId): void;
  /** The points of this dress are there, so it can form again. */
  points?(dress: DressId): void;
  /** This part of the path is on the canvas now, so its poster can go. */
  drawn?(act: HTMLElement): void;
  /** The first picture is on the canvas. */
  first?(): void;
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
  private readonly blobs: Mesh[] = [];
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
  /** What this display and this device can do. */
  private readonly pace = newPace();
  private samples: number[] = [];
  private sampled = 0;
  private covered = false;
  private settle = 0;
  private readonly legJobs: (Promise<void> | undefined)[] = [];
  private readonly tries = [0, 0, 0];
  private clothTries = 0;
  /** Ends all listeners and downloads of this world. */
  private readonly end = new AbortController();
  private readonly watcher = new ResizeObserver(() => this.resize());
  /** Shaders that the browser still prepares. The renderer must wait for them before it goes. */
  private readonly compiling = new Set<Promise<unknown>>();
  /** Until this time, slow frames say nothing: the scene prepares a new part. */
  private quiet = 0;
  private readonly shownActs = new Set<ActId>();
  private disposed = false;
  /** The film before the path. It is on the screen until the path covers it. */
  film: FilmSource | undefined;
  private filmJob: Promise<void> | undefined;
  private strands: Strands | undefined;
  private cloths: Cloths | undefined;
  /** The free part of the screen for the film, between the header and the player. */
  private safeTop = 0;
  private safeBottom = 0;
  private readonly spots: HotspotView[] = [];
  private readonly pool: HotspotView[] = [];
  private showing = false;
  /** Size of the painting while the band is on the screen: the same for both scenes. */
  private wiping = false;
  private tick = 0;
  private readonly shot = newShot();
  private readonly shot2 = newShot();
  private readonly layerA = [PLACES.courtyard, null as unknown as Plate] as [Place, Plate];
  private readonly layerB = [PLACES.courtyard, null as unknown as Plate] as [Place, Plate];
  private weaving = 0;
  private after: PlaceId = 'trail';
  private actNow: ActId = 'opening';
  private onStage = false;
  private formed = 0;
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
    // The dresses of stitches stand on the painted ground, so each one has a soft shadow of its own.
    for (let i = 0; i < 3; i++) {
      const blob = new Mesh(this.shadowCatcher.geometry, this.blobMaterial());
      blob.rotation.x = -Math.PI / 2;
      blob.position.y = 0.003;
      blob.visible = false;
      this.blobs.push(blob);
      this.scene.add(blob);
    }
    // The ground around the stone seat. It has the colour of the painted ground and fades into the painting.
    this.contact = new Mesh(new PlaneGeometry(11, 11), new ShaderMaterial({
      transparent: true, depthWrite: false, toneMapped: false,
      uniforms: { uA: { value: new Color() }, uB: { value: new Color() }, uS: { value: new Color() }, uK: { value: 1 } },
      vertexShader: 'varying vec2 vP; void main(){ vP = position.xy; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: `varying vec2 vP; uniform vec3 uA, uB, uS; uniform float uK;
        float h(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
        float n(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(h(i), h(i + vec2(1, 0)), f.x), mix(h(i + vec2(0, 1)), h(i + vec2(1, 1)), f.x), f.y); }
        void main() {
          float d = length(vP);
          if (d > 5.4 || uK < 0.004) discard;
          float broad = n(vP * 1.3) * 0.6 + n(vP * 3.1) * 0.4, fine = n(vP * vec2(38.0, 13.0)) * 0.6 + n(vP * 61.0) * 0.4;
          vec3 c = mix(uA, uB, smoothstep(0.25, 0.75, broad * 0.75 + fine * 0.25));
          c *= 0.93 + 0.14 * fine;
          c = mix(c, uS, 0.62 * (1.0 - smoothstep(0.9, 1.75, d + 0.12 * broad)));
          float a = uK * (1.0 - smoothstep(1.7, 4.6, d + (broad - 0.5) * 1.5));
          if (a < 0.004) discard;
          gl_FragColor = vec4(c, a);
        }`,
    }));
    this.contact.rotation.x = -Math.PI / 2;
    this.contact.renderOrder = -1;
    this.scene.add(this.contact);

    for (const id of DRESSES) this.slots.set(id, { lite: false, smallCloud: false, fresh: 0, whole: false, view: newView(), override: null, replay: -1 });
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
    document.addEventListener('visibilitychange', () => { this.settled(); this.checked = -Infinity; this.checking = null; if (document.hidden) this.stop(); else this.wake(); }, { signal });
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

  /** Downloads a file and reads it. It ends with the world, or after the deadline. */
  private async fetched<T>(url: string, read: (r: Response) => Promise<T>): Promise<T> {
    const one = new AbortController(), stop = () => one.abort();
    const timer = setTimeout(stop, DEADLINE);
    this.end.signal.addEventListener('abort', stop, { once: true });
    try {
      this.alive();
      const r = await fetch(url, { signal: one.signal });
      if (!r.ok) throw new Error(`${url}: ${r.status}`);
      return await read(r);
    } finally {
      clearTimeout(timer);
      this.end.signal.removeEventListener('abort', stop);
    }
  }
  private grab(url: string): Promise<ArrayBuffer> { return this.fetched(url, (r) => r.arrayBuffer()); }

  /** A timer that ends with the world. */
  private later(ms: number, then: () => void): void {
    const id = setTimeout(() => { this.timers.delete(id); if (!this.disposed) then(); }, ms);
    this.timers.add(id);
  }
  private readonly timers = new Set<ReturnType<typeof setTimeout>>();

  /** Work for the graphics card waits until the page is visible. */
  private async prepare(): Promise<void> {
    await this.when(() => !document.hidden);
    this.alive();
    this.settled(1500);
  }

  /** One heavy job in one frame: waits until the present frame is on the screen and the page has a moment. */
  private async breath(): Promise<void> {
    // A hidden page has no frames, and the graphics card belongs to other pages then.
    await this.when(() => !document.hidden);
    await new Promise<void>((done) => {
      requestAnimationFrame(() => { if ('requestIdleCallback' in window) requestIdleCallback(() => done(), { timeout: 160 }); else setTimeout(done, 8); });
    });
    this.alive();
  }

  /** Prepares the shaders of a part before it shows for the first time. */
  private async compileLater(object: Object3D): Promise<void> {
    await this.ready(this.renderer.compileAsync(object, this.camera, this.scene));
  }
  private async ready(job: Promise<unknown>): Promise<void> {
    this.compiling.add(job);
    try { await job; } catch { /* It compiles at its first frame then. */ } finally { this.compiling.delete(job); }
  }

  /** A picture that is decoded outside the main thread, and goes to the graphics card in a frame of its own. */
  private readonly picture = async (url: string): Promise<Texture> => {
    let map: Texture;
    try {
      map = new Texture(await createImageBitmap(await this.fetched(url, (r) => r.blob()), { imageOrientation: 'flipY', premultiplyAlpha: 'none', colorSpaceConversion: 'none' }));
      map.flipY = false;
      map.needsUpdate = true;
    } catch {
      this.alive();
      map = await this.tex.loadAsync(url);
    }
    if (this.disposed) release(map);
    this.alive();
    return map;
  };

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
        await acquire([artUrl(id, small, this.tall), depthUrl(id, this.tall)], this.picture, async ([map, depth]) => {
          await this.prepare();
          const plate = preparePlate(map!, depth!, Math.min(4, this.renderer.capabilities.getMaxAnisotropy()));
          this.renderer.initTexture(map!);
          this.renderer.initTexture(depth!);
          await this.breath();
          // With the light room in the scene, the shaders of the things are the ones that the film uses.
          this.scene.environment ??= this.env(id).texture;
          this.env(id);
          await this.breath();
          if (!this.pieces.has(id)) this.buildPiece(id);
          for (const p of this.pieces.get(id)!) await this.compileLater(p.group);
          this.alive();
          this.plates.set(id, plate);
        });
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
    for (const p of list) { p.amount = revealable(p.group); p.group.visible = false; this.scene.add(p.group); }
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
    await this.breath();
    const g = await this.gltf.parseAsync(file, '');
    const dress = new Dress(m, g.scene, this.tier.shadows);
    // The world can end while the file is read.
    if (this.disposed) { dress.dispose(); this.alive(); }
    dress.setReveal(1);
    dress.object.visible = false;
    this.scene.add(dress.object);
    try {
      for (const map of dress.maps()) { await this.breath(); this.renderer.initTexture(map); }
      await this.compile(dress);
      await this.breath();
      dress.warm = true;
    } catch (e) {
      this.scene.remove(dress.object);
      dress.dispose();
      throw e;
    }
    return dress;
  }

  private loadDress(id: DressId, light: boolean): Promise<void> {
    const slot = this.slots.get(id)!;
    if (!slot.dressJob) {
      const lite = light || this.tier.lite;
      slot.dressJob = this.makeDress(id, lite).then((dress) => {
        slot.dress = dress;
        slot.lite = lite;
        this.wake();
        this.on.ready?.(id);
        // The device can have needed a lower tier in the meantime.
        if (this.tier.lite && !lite) void this.exchange(id, true);
      });
      slot.dressJob.catch(() => { slot.dressJob = undefined; });
    }
    return slot.dressJob;
  }

  /** The points come on their own. The dress also works without them. */
  private loadCloud(id: DressId, light: boolean): Promise<void> {
    const slot = this.slots.get(id)!;
    if (!slot.cloudJob) {
      const small = light || this.tier.lite;
      slot.cloudJob = this.grab(cloudUrl(id, small)).then((file) => {
        this.alive();
        slot.cloud = new ThreadCloud(file, this.tier.points);
        slot.smallCloud = small;
        this.scene.add(slot.cloud.object);
        this.wake();
        this.on.points?.(id);
      });
      slot.cloudJob.catch(() => { slot.cloudJob = undefined; });
    }
    return slot.cloudJob;
  }

  /** Shows the place that is on the screen first. The others load after it, when the film plays or the visitor starts to walk. */
  async begin(): Promise<void> {
    this.measure();
    await this.uncovered();
    const first = LEG_OF[this.current()];
    void this.probe().then(() => { this.measured = true; this.wake(); });
    for (const job of this.backdrop.prepare(this.renderer)) void this.ready(job);
    void this.compileLater(this.overlay);
    void this.compileLater(this.flurry.object);
    void this.compileLater(this.contact);
    for (let round = 1; ; round++) {
      try { await this.loadPlate(LEGS[first]!.places[0]!); break; } catch (e) {
        this.alive();
        if (round === 3) throw e;
        await new Promise<void>((done) => this.later(1200 * round, done));
      }
    }
    this.wake();
    const rest = async () => {
      await this.loadLeg(first, this.filming());
      await this.when(() => this.walking() || (this.filming() && this.film!.playing));
      for (let left = LEGS.map((_, i) => i).filter((i) => i !== first); left.length;) {
        await this.uncovered();
        await this.when(() => !document.hidden);
        const at = LEG_OF[this.current()];
        // The place on the screen comes first, then the places after it.
        const next = left.find((i) => i >= at) ?? left[0]!;
        left = left.filter((i) => i !== next);
        await this.loadLeg(next, this.filming());
      }
      void this.when(() => this.filming() && this.film!.playing).then(() => this.loadCloths()).catch(() => {});
      // Who walks the path comes close to the dresses, so the full models replace the light ones of the film.
      await this.walked();
      for (let round = 0; round < 3; round++) {
        await this.uncovered();
        const at = LEG_OF[this.current()];
        const next = [at, 0, 1, 2].map((i) => LEGS[i]!.dress).find((id) => this.slots.get(id)!.lite || this.slots.get(id)!.smallCloud);
        if (!next || this.tier.lite) break;
        await Promise.all([this.exchange(next, false), this.moreThreads(next)]);
      }
    };
    rest().catch((e: unknown) => { if (!this.disposed && import.meta.env.DEV) console.warn(e); });
  }

  /** One leg of the path: its paintings, then its dress. A second call gives the same job, or a new one after a failure. */
  private loadLeg(i: number, light: boolean): Promise<void> {
    return (this.legJobs[i] ??= (async () => {
      const { places, dress } = LEGS[i]!;
      try {
        const plates = Promise.all(places.map((p) => this.loadPlate(p)));
        // The first dress forms close to the camera at the start of the film, so it has all its points at once.
        this.loadCloud(dress, light && i > 0).catch(() => this.again(i));
        await plates;
        await this.loadDress(dress, light);
      } catch (e) {
        // The poster stays for this place.
        if (import.meta.env.DEV) console.warn(e);
        this.again(i);
      }
    })());
  }

  /** The pictures of the hanging cloths. Only the film shows them. */
  private async loadCloths(): Promise<void> {
    this.alive();
    if (!this.filmJob) {
      this.cloths ??= this.addCloths();
      const cloths = this.cloths;
      this.filmJob = cloths.load(stepUrls, this.picture, async (t) => { await this.breath(); this.renderer.initTexture(t); }).then(async () => {
        this.alive();
        await this.compileLater(cloths.group);
        this.alive();
        this.settled(1000);
        this.wake();
      });
      this.filmJob.catch(() => this.later(2500, () => { this.filmJob = undefined; if (++this.clothTries < 4) this.loadCloths().catch(() => {}); }));
    }
    return this.filmJob;
  }

  private addCloths(): Cloths {
    const c = new Cloths(this.tier.detail, [[YARN['haku-patasi'][0], YARN['haku-patasi'][1]], [YARN['gunyu-cholo'][1], YARN['gunyu-cholo'][0]], [YARN.bakkhu[0], YARN.bakkhu[2]]]);
    this.scene.add(c.group);
    return c;
  }

  /** Is this part of the film there? The parts are the bits of needsAt in the film script. */
  has(part: number): boolean {
    if (part === 8) return !!this.cloths?.ready;
    if (part === 16) return DRESSES.every((id) => !!this.slots.get(id)!.cloud);
    const leg = LEGS[part >> 1]!, slot = this.slots.get(leg.dress)!;
    return leg.places.every((p) => this.plates.has(p)) && !!slot.dress && !!slot.cloud;
  }

  /** The visitor went to this part of the film. It does not wait for its turn. */
  want(part: number): void {
    if (part === 8) void this.loadCloths().catch(() => {});
    else if (part === 16) for (const id of DRESSES) void this.loadCloud(id, id !== DRESSES[0]).catch(() => {});
    else void this.loadLeg(part >> 1, true);
  }

  /** Wind and drifting threads stand at this time. */
  setClock(seconds: number): void { this.time = seconds; }

  /** The film starts: its long threads come, and its next parts load. */
  play(source: FilmSource): void {
    this.film = source;
    if (!this.strands) {
      this.strands = new Strands(STRANDS[this.tier.detail]!, [18, 28, 40][this.tier.detail]!);
      this.scene.add(this.strands.object);
      void this.compileLater(this.strands.object);
    }
    this.wake();
  }

  /** A part of this leg did not come. Try again later, but not for ever. */
  private again(i: number): void {
    if (this.disposed || ++this.tries[i]! > 4) return;
    this.later(2500 * this.tries[i]!, () => {
      this.legJobs[i] = undefined;
      void this.loadLeg(i, this.filming());
    });
  }

  /** A visitor who jumps to a far place does not wait for the places before it. */
  private jump(): void {
    clearTimeout(this.settle);
    this.settle = window.setTimeout(() => {
      this.measure();
      if (!this.disposed && !this.covered && this.walking()) void this.loadLeg(LEG_OF[this.current()], false);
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

  /** Waits for the scroll or for the page to show. When the world ends, it fails. */
  private when(test: () => boolean): Promise<void> {
    const { signal } = this.end;
    if (signal.aborted) return Promise.reject(new Error('The scene has ended'));
    if (test()) return Promise.resolve();
    return new Promise((done, lost) => {
      const found = new AbortController();
      const over = () => { found.abort(); lost(new Error('The scene has ended')); };
      const look = () => {
        if (!test()) return;
        signal.removeEventListener('abort', over);
        found.abort();
        done();
      };
      signal.addEventListener('abort', over, { once: true });
      addEventListener('scroll', look, { passive: true, signal: found.signal });
      addEventListener('dress:look', look, { signal: found.signal });
      document.addEventListener('visibilitychange', look, { signal: found.signal });
    });
  }

  /** Resolves when the visitor starts to walk. Before that, only the first dress loads. */
  private walked(): Promise<void> { return this.when(() => this.walking()); }
  private walking(): boolean { return scrollY >= (this.act('opening').top) + this.h * 0.2; }
  /** The film covers the screen, and the path is not on it yet. */
  private filming(): boolean { return !!this.film && this.act('opening').enter < 0.5; }

  /** Another reason to look at the conditions again: the film starts or stops. */
  nudge(): void { dispatchEvent(new Event('dress:look')); }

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
    this.safeTop = document.querySelector<HTMLElement>('.site-head')?.offsetHeight ?? 0;
    this.safeBottom = wordRoom(this.w, this.h, this.safeTop, document.querySelector<HTMLElement>('[data-film-bar]')?.offsetHeight ?? 0);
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
    if (!this.running && this.measured && this.plates.size && !document.hidden && !this.disposed) {
      this.running = true;
      this.last = 0;
      this.raf = requestAnimationFrame(this.frame);
    }
  }

  private stop(): void { this.running = false; cancelAnimationFrame(this.raf); }

  private readonly frame = (now: number): void => {
    if (!this.running) return;
    this.raf = requestAnimationFrame(this.frame);
    if (this.checking) { this.check(now); return; }
    if (this.last && now - this.last < 1000 / this.tier.fps - 3) return;
    const dt = this.last ? Math.min((now - this.last) / 1000, 0.1) : 0.016;
    if (this.last) this.adapt(now - this.last);
    this.last = now;
    this.measure();
    // Without a painting there is nothing to draw. Its arrival wakes the loop.
    if (this.covered || !this.plates.size) { this.stop(); return; }
    const film = this.film && this.act('opening').enter < 1 ? this.film : undefined;
    const rest = film ? !film.playing : this.still;
    if (!rest) this.time += dt;
    const busy = this.draw(dt);
    if (rest) {
      this.dirty = busy ? 3 : this.dirty - 1;
      if (this.dirty <= 0) { this.stop(); void this.probe(); }
    }
  };

  /** Forget the measured frames, and measure again after this time. */
  private settled(ms = 600): void {
    this.samples = [];
    this.sampled = 0;
    this.pace.slow = 0;
    this.quiet = Math.max(this.quiet, performance.now() + ms);
  }

  /** Very slow frames: go to the next lower tier. Slow frames: lower the resolution, then stop the shadows. */
  private adapt(ms: number): void {
    // A covered window gets about one frame in a second. That says nothing about the device.
    if (ms > 900 || performance.now() < this.quiet) return;
    this.samples.push(ms);
    this.sampled += ms;
    if (this.samples.length < 45 && (this.sampled < 3000 || this.samples.length < 6)) return;
    const mid = median(this.samples);
    this.samples.length = 0;
    this.sampled = 0;
    const slow = this.pace.slow, cut = this.pace.cut;
    const step = judge(this.pace, mid, 1000 / this.tier.fps, { dpr: this.dpr, canTier: this.canTier && this.tier.id !== 'low', shadows: this.key.castShadow });
    if (step.do !== 'keep' && step.do !== 'undo' && performance.now() - this.checked > 20_000) {
      // The display can be another one than at the start. Measure it before anything gets worse.
      this.pace.slow = slow; this.pace.cut = cut;
      this.checking = []; this.checkAt = 0;
      return;
    }
    if (step.do === 'cut' || step.do === 'undo') { this.dpr = step.dpr; const { slow, cut } = this.pace; this.resize(); this.pace.slow = slow; this.pace.cut = cut; }
    else if (step.do === 'tier') { const next = this.on.slower?.(this.tier); if (next) this.stepDown(next); else this.canTier = false; }
    else if (step.do === 'shadows') { this.key.castShadow = false; this.key.shadow.dispose(); this.shadowCatcher.visible = false; }
  }

  /** Time of the last measurement of the display, and the gaps of a measurement that runs now. */
  private checked = -Infinity;
  private checking: number[] | null = null;
  private checkAt = 0;
  /** For some frames nothing is drawn. The last picture stays, and the gaps show the speed of the display. */
  private check(now: number): void {
    if (this.checkAt) this.checking!.push(now - this.checkAt);
    this.checkAt = now;
    if (this.checking!.length < 10) return;
    learn(this.pace, this.checking!);
    this.checking = null;
    this.checked = performance.now();
    this.last = 0;
  }

  private canTier = true;
  /** The display is measured, so the first picture can come. */
  private measured = false;
  private probing = false;
  private probeAfter = 0;
  /** Measures the display while nothing is drawn: before the first picture, and in a pause, at most once in 10 seconds. */
  private probe(): Promise<void> {
    if (this.probing || performance.now() < this.probeAfter) return Promise.resolve();
    this.probing = true;
    this.probeAfter = performance.now() + 10_000;
    return new Promise((done) => {
      const gaps: number[] = [];
      let last = 0;
      const next = (now: number) => {
        if (last) gaps.push(now - last);
        last = now;
        if (this.disposed || document.hidden || this.running || gaps.length >= 20) {
          if (gaps.length >= 20) { learn(this.pace, gaps); this.checked = performance.now(); }
          this.probing = false;
          done();
        } else requestAnimationFrame(next);
      };
      requestAnimationFrame(next);
    });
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
      if (tier.lite && slot.dress && !slot.lite) void this.exchange(id, true);
    }
    this.strands?.limit(STRANDS[tier.detail]!);
    this.resize();
  }

  /** Puts the light model in the place of the full one, or the other way round. */
  private async exchange(id: DressId, lite: boolean): Promise<void> {
    const slot = this.slots.get(id)!, old = slot.dress;
    if (!old || slot.lite === lite) return;
    slot.lite = lite;
    let dress: Dress;
    // If the other model does not come, the present one stays.
    try { dress = await this.makeDress(id, lite); } catch { slot.lite = !lite; return; }
    if (this.tier.lite && !lite) { this.scene.remove(dress.object); dress.dispose(); slot.lite = true; return; }
    dress.adopt(old);
    slot.dress = dress;
    this.scene.remove(old.object);
    old.dispose();
    this.wake();
  }

  /** Loads the full file of points. The change happens while no points of this dress are on the screen. */
  private async moreThreads(id: DressId): Promise<void> {
    const slot = this.slots.get(id)!;
    if (!slot.smallCloud || !slot.cloud) return;
    try {
      const file = await this.grab(cloudUrl(id, false));
      this.alive();
      slot.nextCloud = new ThreadCloud(file, this.tier.points);
      slot.smallCloud = false;
    } catch { /* The small file is good enough. */ }
  }

  /** Draw one frame now, for screenshots and tests. */
  snapshot(): void { this.measure(); this.draw(10); }

  // ---------- the shot of the scroll

  private readonly nothing: ActState = { el: document.body, enter: 0, q: 0, top: 0, height: 1 };
  private act(id: ActId): ActState { return this.acts.get(id) ?? this.nothing; }

  /** What the scroll position shows. Also says how far the woven band is, and which place comes below it. */
  private journeyShot(s: Shot, dt: number): void {
    const still = this.still;
    // Which place, and how far into the change.
    const weave1 = this.act('walk1').enter, mist1 = this.act('gunyu').enter, weave2 = this.act('walk2').enter, mist2 = this.act('bakkhu').enter;
    // The woven band goes up with the page. The old place stays above it, and the next place (after) shows below it.
    let from: PlaceId = 'courtyard', to: PlaceId | null = null, mix = 0, weave = 0, after: PlaceId = 'trail', act: ActId = 'opening';
    if (weave1 < 1) { act = this.act('haku').enter > 0.5 ? 'haku' : 'opening'; weave = weave1; }
    else if (weave2 < 1) {
      from = 'trail'; act = mist1 > 0.5 ? 'gunyu' : 'walk1'; weave = weave2; after = 'pass';
      if (mist1 > 0) { to = 'terraces'; mix = mist1; }
    } else {
      from = 'pass'; act = mist2 > 0.5 ? 'bakkhu' : 'walk2';
      if (mist2 > 0) { to = 'highland'; mix = mist2; }
    }
    if (still) mix = mix > 0.5 ? 1 : 0;
    if (mix >= 1 && to) { from = to; to = null; mix = 0; }
    s.from = from; s.to = to; s.mix = to ? mix : 0;
    this.weaving = weave; this.after = after; this.actNow = act;

    // Which dress is on the path now.
    const id: DressId = act === 'opening' || act === 'haku' ? 'haku-patasi' : act === 'walk1' || act === 'gunyu' ? 'gunyu-cholo' : 'bakkhu';
    const onStage = !!DRESS_OF[act] || (to !== null && mix > 0.2);
    const slot = this.slots.get(id)!, v = slot.view, opening = this.act('opening').q;
    const rect = this.stageRect.get(id);
    const cx = rect?.cx ?? this.w / 2, cy = rect?.cy ?? this.h / 2, rh = rect?.h ?? this.h;
    s.dress = id; this.onStage = onStage;

    // Formation: 0 is noise, 1 is the finished dress.
    let form: number;
    if (id === 'haku-patasi') form = act === 'haku' ? 1 : smooth(0.1, 0.94, opening) * 0.98 + (opening > 0.94 ? 0.02 : 0);
    else form = clamp(this.act(id === 'gunyu-cholo' ? 'gunyu' : 'bakkhu').q / 0.4);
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
    const early = act === 'opening' && opening < 0.3 && !!slot.cloudJob;
    for (const o of this.slots.values()) if (o !== slot || !onStage) o.whole = false;
    if (onStage && slot.dress && !slot.cloud && !early) slot.whole = true;
    else if (slot.whole && slot.cloud && form >= 0.98) slot.whole = false;
    if (slot.whole) form = 1;
    else if (!slot.cloud) form = 0;
    this.formed = form;

    // Camera.
    const H = model(id).height;
    const fit = clamp((rh * 0.88) / this.h, 0.2, 1);
    const base = (H * 0.54) / TAN / fit;
    const arrive = act === 'opening' && !still ? smooth(0, 0.62, opening) : 1;
    const settle = act === 'opening' && !still ? smooth(0.5, 0.98, opening) : 1;
    const lead = Math.max(6.6, 2.2 / 0.8 / (2 * TAN * (this.w / this.h))) + 1.15;
    // Each new place opens wide, then the camera comes near while the dress forms.
    const wide = still || (act !== 'gunyu' && act !== 'bakkhu' && !to) ? 0 : 1 - smooth(0.02, 0.4, this.act(id === 'gunyu-cholo' ? 'gunyu' : 'bakkhu').q);
    s.dist = (base / v.zoom) * (1 + 0.6 * wide) + (1 - arrive) * lead;
    const px = still ? 0 : this.pointer.x, py = still ? 0 : this.pointer.y;
    const walkPush = act === 'walk1' ? this.act('walk1').q : act === 'walk2' ? this.act('walk2').q : 0;
    s.fx = v.focus.x; s.fy = v.focus.y + (1 - arrive) * 0.35; s.fz = v.focus.z;
    s.pitch = v.pitch;
    s.dx = (cx - this.w / 2) * settle; s.dy = (cy - this.h / 2) * settle;

    // The painting: a slow walk forward, and parallax with the pointer.
    const go = act === 'opening' ? arrive * 0.55 : act === 'walk1' || act === 'walk2' ? walkPush * 1.5 : 0.55;
    s.bx = px * 0.12 + Math.sin(this.time * 0.05) * (still ? 0 : 0.05);
    s.by = 0.06 * v.pitch - py * 0.05;
    s.bz = -go - (v.zoom - 1) * 0.12;
    s.window = act === 'opening' && arrive < 0.995 && !still;
    s.windowZ = base + 1.15;
    s.props = 1;
    s.air = act === 'walk1' || act === 'walk2' ? smooth(0, 0.2, walkPush) : 1;
    // The courtyard starts dark. The lamps come up as the dress forms.
    s.dim = act === 'opening' ? 0.5 + 0.5 * smooth(0.15, 0.95, still ? 1 : opening) : 1;
    s.shadow = onStage ? form : 0;

    for (let i = 0; i < 3; i++) {
      const did = DRESSES[i]!, o = this.slots.get(did)!, f = s.figures[i]!, mine = did === id && onStage;
      f.form = form; f.x = 0;
      f.mesh = mine && o.dress ? smooth(0.8, 0.98, form) : 0;
      f.yaw = v.yaw + (still ? 0 : (Math.sin(this.time * 0.22) * 0.05 + px * 0.05) * this.sway);
      f.cloudYaw = v.yaw * smooth(0.5, 0.9, form);
      const fade = mine ? (o.dress ? 1 - smooth(0.9, 0.995, form) : 1) : 0;
      f.cloud = fade * (act === 'opening' || did === 'haku-patasi' ? 1 : smooth(0.35, 1, to ? mix : 1));
      f.spread = act === 'opening' ? 1.5 : 1.1;
    }
  }

  // ---------- the shot of the film

  /** Turns the fractions of the film script into metres and pixels for this screen. */
  private filmShot(f: FilmShot, s: Shot): void {
    const free = this.h - this.safeTop - this.safeBottom, H = 1.655;
    let scale = (f.size * free) / H;
    if (f.span > 0) scale = Math.min(scale, (f.room * this.w) / f.span);
    s.dist = this.h / (scale * 2 * TAN);
    // The camera never stands quite still, also while the film waits for a file.
    const t = this.time, near = Math.min(1, s.dist / 4);
    const px = this.pointer.x, py = this.pointer.y;
    s.from = f.from; s.to = f.to; s.mix = f.mix; s.dress = f.dress;
    s.dim = f.dim; s.light = f.light; s.blur = f.blur;
    s.fx = f.fx + Math.sin(t * 0.31) * 0.012 * near; s.fy = f.fy + Math.sin(t * 0.23) * 0.008 * near; s.fz = 0;
    s.pitch = f.pitch + py * 0.012;
    s.dx = f.ax * this.w; s.dy = (this.safeTop - this.safeBottom) / 2 + f.ay * free;
    s.bx = f.bx + px * 0.1 + Math.sin(t * 0.05) * 0.05; s.by = -py * 0.04 + Math.sin(t * 0.17) * 0.01; s.bz = -f.bz;
    s.window = false; s.props = f.props; s.air = f.air;
    s.shadow = 0;
    for (let i = 0; i < 3; i++) {
      const a = f.figures[i]!, b = s.figures[i]!;
      b.form = a.form; b.x = a.x; b.spread = f.spread;
      b.mesh = a.solid ? smooth(0.8, 0.98, a.form) : 0;
      b.yaw = a.yaw + Math.sin(t * 0.22) * 0.04 + px * 0.05;
      b.cloudYaw = b.yaw * smooth(0.5, 0.9, a.form);
      b.cloud = a.show * this.slots.get(DRESSES[i]!)!.fresh * (a.solid ? 1 - smooth(0.9, 0.995, a.form) : 1);
      b.stitch = f.scene === 3 ? 1 : 0;
      if (a.solid) s.shadow = a.form;
    }
    s.strands = f.strands; s.gather = f.gather; s.gatherX = f.gatherX;
    s.cloth = f.cloth; s.fray = f.fray; s.gap = f.gap; s.lift = f.lift;
    for (let i = 0; i < 3; i++) s.steps[i] = f.steps[i]!;
  }

  // ---------- painting a shot

  /** Paints one shot into the screen between `bottom` and `top` (0 is the lower edge, 1 the upper edge). */
  private paint(s: Shot, top = 1, bottom = 0): void {
    const r = this.renderer;
    const plateA = this.plates.get(s.from) ?? this.plates.get('courtyard') ?? this.plates.values().next().value;
    if (!plateA) return;
    const plateB = s.to ? this.plates.get(s.to) : undefined;
    const mix = s.to ? s.mix : 0;
    const near: PlaceId = s.to && mix > 0.5 ? s.to : s.from;
    const pf = PLACES[s.from], pt = s.to ? PLACES[s.to] : pf;

    mixRig(pf.light, pt.light, mix, this.rig);
    this.fog.color.lerpColors(pf.fog, pt.fog, mix);
    const l = this.rig;
    this.hemi.color.copy(l.sky); this.hemi.groundColor.copy(l.ground); this.hemi.intensity = l.hemi;
    this.key.color.copy(l.key); this.key.position.copy(l.keyFrom); this.key.intensity = l.keyPower;
    this.rim.color.copy(l.rim); this.rim.position.copy(l.rimFrom); this.rim.intensity = l.rimPower;
    this.fill.color.copy(l.fill); this.fill.intensity = l.fillPower;
    this.soft.color.copy(l.soft); this.soft.intensity = l.softPower;
    // A new light room is work for the loader, not for a frame.
    this.scene.environment = (this.envs.get(near) ?? this.envs.get(s.from) ?? this.envs.values().next().value)?.texture ?? null;
    this.scene.environmentIntensity = l.env;
    r.toneMappingExposure = l.exposure * s.light;

    const aspect = this.w / this.h, dist = s.dist;
    const px = this.still && !this.showing ? 0 : this.pointer.x, py = this.still && !this.showing ? 0 : this.pointer.y;
    this.camera.position.set(s.fx + px * 0.1, Math.max(0.1, s.fy + Math.sin(s.pitch) * dist - py * 0.05), s.fz + Math.cos(s.pitch) * dist);
    this.camera.lookAt(s.fx, s.fy, s.fz);
    this.camera.aspect = aspect;
    this.camera.setViewOffset(this.w, this.h, -s.dx, -s.dy, this.w, this.h);
    this.camera.updateProjectionMatrix();
    this.camera.updateMatrixWorld();
    this.fog.near = dist + 2.2; this.fog.far = dist + 26;

    this.backdrop.fit(this.w, this.h, s.dy * 0.85 + s.lift * this.h, plateA.aspect);
    this.backdrop.camera.position.set(s.bx, s.by, s.bz);
    const px2 = (this.h * this.dpr) / (2 * TAN);
    const wind = Math.sin(this.time * 0.37) * 0.5 + Math.sin(this.time * 0.83) * 0.3;

    // Things of the place.
    for (const [pid, list] of this.pieces) for (const p of list) {
      p.group.visible = pid === near && s.props > 0.002;
      if (!p.group.visible) continue;
      if (p.amount) p.amount.value = s.props;
      p.update?.(this.time, wind);
    }
    if (this.window) {
      this.window.group.position.z = s.windowZ;
      this.window.group.visible = s.window;
      if (s.window) this.window.update(this.time);
    }
    const cm = (this.contact.material as ShaderMaterial).uniforms;
    const snowy = near === 'highland';
    this.contact.visible = snowy || near === 'terraces';
    this.contact.position.y = -0.112;
    cm.uK!.value = s.props;
    (cm.uA!.value as Color).copy(snowy ? SNOW[0] : GRASS[0]);
    (cm.uB!.value as Color).copy(snowy ? SNOW[1] : GRASS[1]);
    (cm.uS!.value as Color).copy(snowy ? SNOW[2] : GRASS[2]);

    // Dresses and points.
    for (let i = 0; i < 3; i++) {
      const o = this.slots.get(DRESSES[i]!)!, f = s.figures[i]!;
      if (o.dress) {
        // A new model goes to the graphics card in one frame before it is needed. Nothing of it shows yet.
        if (o.dress.warm && f.mesh === 0) { o.dress.setReveal(0.0031); o.dress.shade(false); o.dress.warm = false; } else o.dress.setReveal(f.mesh);
        if (f.mesh > 0) {
          o.dress.object.position.x = f.x;
          o.dress.turntable.rotation.y = f.yaw;
          o.dress.object.updateMatrixWorld(true);
        }
      }
      if (o.cloud) {
        o.cloud.object.position.x = f.x;
        o.cloud.object.rotation.y = f.cloudYaw;
        o.cloud.set(clamp(f.form / 0.86), f.cloud, this.time, px2, f.spread, wind, f.stitch);
      }
    }
    for (let i = 0; i < 3; i++) {
      const f = s.figures[i]!, blob = this.blobs[i]!, on = f.stitch * f.cloud * smooth(0.7, 1, f.form);
      blob.visible = on > 0.01;
      if (blob.visible) { blob.position.x = f.x; (blob.material as ShaderMaterial).uniforms.uA!.value = on; }
    }
    this.shadowCatcher.visible = s.shadow > 0.6 && (this.key.castShadow || !this.tier.shadows);
    const sm = this.shadowCatcher.material;
    if (sm instanceof ShaderMaterial) sm.uniforms.uA!.value = smooth(0.6, 1, s.shadow);
    else (sm as ShadowMaterial).opacity = 0.36 * smooth(0.7, 1, s.shadow);

    this.flurry.set(this.time, px2, s.air * (pf.snow + (pt.snow - pf.snow) * mix), s.air * (pf.motes + (pt.motes - pf.motes) * mix), dist + 3);
    this.strands?.set(s.strands, s.gather, s.gatherX, this.time, dist, 2 * TAN * dist * aspect, 2 * TAN * dist, this.w * this.dpr, this.h * this.dpr, this.dpr, YARN[s.dress]);
    this.cloths?.set(s.cloth, s.steps, s.fray, s.gap, this.time, 0.35 + 0.65 * Math.min(1, s.dim + 0.2));

    this.veil.copy(this.fog.color);
    const cut = top < 1;
    if (cut) {
      r.setScissor(0, 0, this.w, Math.ceil(Math.max(0, top) * this.h));
      r.setScissorTest(true);
      r.clearDepth();
    } else {
      // What the next picture covers needs no paint.
      if (bottom > 0) { r.setScissor(0, Math.floor(Math.min(1, bottom) * this.h), this.w, this.h); r.setScissorTest(true); }
      r.setClearColor(this.fog.color, 1);
      r.clear();
    }
    this.layerA[0] = pf; this.layerA[1] = plateA;
    if (plateB) { this.layerB[0] = pt; this.layerB[1] = plateB; }
    // The painting behind the film may have fewer pixels on a slow graphics card, and out of focus it needs only a few.
    const fine = !this.showing ? 1 : s.blur > 0.995 && !this.wiping ? 0.4 : this.tier.detail < 2 ? 0.7 : 1;
    if (fine < 1) this.backdrop.renderSmall(r, fine, this.time, this.layerA, plateB && s.to ? this.layerB : null, mix, this.veil, s.dim, s.blur);
    else this.backdrop.render(r, this.time, this.layerA, plateB && s.to ? this.layerB : null, mix, 0, this.veil, s.dim, s.blur);
    r.render(this.scene, this.camera);
    if (cut || bottom > 0) r.setScissorTest(false);
  }

  /** The woven band. The warp is the cloth of the dress that we leave. The weft is the cloth of the dress that comes. */
  private band(edge: number, left: PlaceId, comes: PlaceId, time: number, half = WEAVE_HALF): void {
    this.weave.set(edge, PLACES[left].thread[0], PLACES[comes].thread[1], PLACES.terraces.thread[2], this.w / this.h, time, half);
    this.renderer.clearDepth();
    this.renderer.render(this.overlay, this.camera);
  }

  /** Tells the film where the named part of the dress and the names under the cloths are. */
  private pin(frame: FilmFrame): void {
    const out = this.film!.spots, m = frame.mark, dress = m.dress < 0 ? undefined : this.slots.get(DRESSES[m.dress]!)!.dress;
    const put = (i: number) => {
      this.tmp.project(this.camera);
      out[i * 2] = ((this.tmp.x + 1) / 2) * this.w; out[i * 2 + 1] = ((1 - this.tmp.y) / 2) * this.h;
    };
    if (dress) { dress.turntable.localToWorld(this.tmp.set(m.x, m.y, m.z)); put(0); }
    if (frame.tags > 0) for (let i = 0; i < 3; i++) { this.tmp.set((i - 1) * frame.a.gap, 0.08, 0); put(i + 1); }
  }

  /** The film, and below it the start of the path when the page moves up. */
  private drawFilm(dt: number, frame: FilmFrame): void {
    this.pointer.lerp(this.pointerTo, damp(dt, 2.6));
    this.showing = true;
    for (const s of this.slots.values()) { s.dress?.update(dt, false); if (s.cloud) s.fresh = Math.min(1, s.fresh + dt / 1.4); }
    // The sun stands still and the dress turns slowly, so its shadow needs no new map for each frame.
    const shadows = this.renderer.shadowMap;
    shadows.autoUpdate = false;
    shadows.needsUpdate = this.tick++ % 3 === 0;
    const half = 0.085, edge = frame.weave * (1 + 2 * half) - half, enter = this.act('opening').enter;
    this.filmShot(frame.a, this.shot);
    const line = this.plates.has('courtyard') ? enter * (1 + 2 * WEAVE_HALF) - WEAVE_HALF : 0;
    this.wiping = frame.weave > 0;
    this.paint(this.shot, 1, Math.max(frame.weave > 0 ? edge : 0, line));
    this.pin(frame);
    if (frame.weave > 0) {
      if (edge > 0) { this.filmShot(frame.b, this.shot); this.paint(this.shot, edge); }
      this.band(edge, SCENE_PLACE[frame.a.scene]!, SCENE_PLACE[frame.b.scene]!, this.time, half);
    }
    this.showing = false;
    shadows.autoUpdate = true;
    if (enter <= 0 || !this.plates.has('courtyard')) return;
    if (line > 0) {
      this.shot2.strands = this.shot2.cloth = 0;
      this.journeyShot(this.shot2, dt);
      this.paint(this.shot2, line);
      this.report('opening');
    }
    this.band(line, 'courtyard', 'terraces', this.film?.playing ? this.time : 0);
  }

  private draw(dt: number): boolean {
    if (!this.plates.size) return false;
    for (const s of this.slots.values()) if (s.nextCloud && s.cloud && !s.cloud.object.visible) {
      this.scene.remove(s.cloud.object);
      s.cloud.dispose();
      s.cloud = s.nextCloud; s.nextCloud = undefined;
      s.cloud.limit(this.tier.points);
      this.scene.add(s.cloud.object);
    }
    const enter = this.act('opening').enter;
    if (this.film && enter < 1) {
      this.drawFilm(dt, this.film.frame(dt));
      this.started();
      this.film.drawn();
      return false;
    }
    const still = this.still, s = this.shot2;
    // The camera follows the wish of the visitor.
    const id = this.dressNow(), slot = this.slots.get(id)!, v = slot.view;
    const k = still ? 1 : damp(dt, 5.5);
    v.yaw += (v.yawTo - v.yaw) * k; v.pitch += (v.pitchTo - v.pitch) * k; v.zoom += (v.zoomTo - v.zoom) * k; v.focus.lerp(v.focusTo, k);
    this.pointer.lerp(this.pointerTo, still ? 1 : damp(dt, 2.6));
    this.journeyShot(s, dt);
    this.sway += ((this.hold ? 0 : 1) - this.sway) * damp(dt, 3);
    const busy = this.onStage && slot.dress ? slot.dress.update(dt, still) : false;
    this.paint(s);

    const weave = this.weaving, after = this.after;
    if (weave > 0) {
      const edge = weave * (1 + 2 * WEAVE_HALF) - WEAVE_HALF;
      const plateC = this.plates.get(after), r = this.renderer;
      if (edge > 0 && plateC) {
        // The next painting stands exactly as it does at the start of its own act.
        const next: DressId = after === 'trail' ? 'gunyu-cholo' : 'bakkhu';
        const at = this.stageRect.get(next), nv = this.slots.get(next)!.view;
        this.backdrop.fit(this.w, this.h, at ? (at.cy - this.h / 2) * 0.85 : 0, plateC.aspect);
        this.backdrop.camera.position.z = -(nv.zoom - 1) * 0.12;
        r.setScissor(0, 0, this.w, Math.ceil(Math.min(1, edge) * this.h));
        r.setScissorTest(true);
        r.clearDepth();
        this.backdrop.render(r, this.time, [PLACES[after], plateC], null, 0, 0, this.veil, 1, 0);
        r.setScissorTest(false);
      }
      this.band(edge, after === 'trail' ? 'courtyard' : 'terraces', after === 'trail' ? 'terraces' : 'highland', still ? 0 : this.time);
    }

    this.report();
    this.started();
    const spots = this.spots, form = this.formed, act = this.actNow;
    let n = 0;
    if (slot.dress && this.onStage) {
      for (const p of slot.dress.slots) {
        const front = slot.dress.hotspot(p, this.camera, this.tmp);
        const at = this.tmp.project(this.camera);
        const spot = (this.pool[n] ??= { id: '', x: 0, y: 0, front: false });
        spot.id = p.part.id; spot.x = ((at.x + 1) / 2) * this.w; spot.y = ((1 - at.y) / 2) * this.h; spot.front = front;
        spots[n++] = spot;
      }
    }
    spots.length = n;
    this.on.frame?.(id, spots, form, this.onStage && form > 0.97 && weave === 0, id === 'haku-patasi' ? (act === 'haku' ? this.act('haku').q : 0) : this.act(id === 'gunyu-cholo' ? 'gunyu' : 'bakkhu').q, this.act('opening').q);
    const moving = Math.abs(v.yawTo - v.yaw) + Math.abs(v.zoomTo - v.zoom) + v.focus.distanceTo(v.focusTo) > 0.002;
    return busy || moving;
  }

  /** Tells the page which parts of the path this picture shows. Their posters can go. */
  private report(only?: ActId): void {
    for (const [aid, s] of this.acts) {
      if (this.shownActs.has(aid) || (only && aid !== only) || s.enter <= 0 || scrollY > s.top + s.height || !this.drawn(aid)) continue;
      this.shownActs.add(aid);
      this.on.drawn?.(s.el);
    }
  }

  private begun = false;
  private started(): void { if (!this.begun) { this.begun = true; this.on.first?.(); } }

  /** The dress of the act that is on the screen. */
  private dressNow(): DressId {
    if (this.act('walk1').enter < 1) return 'haku-patasi';
    return this.act('walk2').enter < 1 ? 'gunyu-cholo' : 'bakkhu';
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.stop();
    clearTimeout(this.settle);
    for (const id of this.timers) clearTimeout(id);
    this.end.abort();
    this.watcher.disconnect();
    for (const s of this.slots.values()) { s.dress?.dispose(); s.cloud?.dispose(); s.nextCloud?.dispose(); }
    for (const l of this.pieces.values()) for (const p of l) p.dispose();
    for (const e of this.envs.values()) e.dispose();
    for (const p of this.plates.values()) { release(p.map); release(p.depth); }
    for (const mesh of [this.shadowCatcher, this.contact]) {
      mesh.geometry.dispose();
      (mesh.material as ShaderMaterial).dispose();
    }
    for (const b of this.blobs) (b.material as ShaderMaterial).dispose();
    this.key.shadow.dispose();
    this.backdrop.dispose(); this.flurry.dispose(); this.weave.dispose(); this.strands?.dispose(); this.cloths?.dispose();
    // three.js still asks for the shaders that it prepares, so the renderer goes last.
    void Promise.allSettled([...this.compiling]).then(() => {
      this.renderer.dispose();
      const gl = this.renderer.getContext();
      if (!gl.isContextLost()) gl.getExtension('WEBGL_lose_context')?.loseContext();
    });
  }
}
export type { Texture, Place };
