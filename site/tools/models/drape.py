"""Garment construction: body envelope, wrapped tubes, fitted pieces, wound bands, cloth simulation,
hanging strings, clipping and trims. Units are metres. theta = 0 is the front (-Y), theta grows to +X."""
from common import *


# ---------------------------------------------------------------- small maths
def rng(seed):
    return np.random.default_rng(seed)


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def noise1(x, seed, octaves=3, per=None):
    """Smooth value noise in -1..1. per: integer period in units of x (for closed rings)."""
    x = np.asarray(x, float)
    out, amp, tot = np.zeros_like(x), 1.0, 0.0
    for o in range(octaves):
        f = 2 ** o
        n = 4096 if per is None else int(per * f)
        t = rng(seed * 97 + o).uniform(-1, 1, n)
        xx = x * f
        i = np.floor(xx).astype(int)
        u = xx - i
        u = u * u * u * (u * (6 * u - 15) + 10)
        out += amp * (t[i % n] * (1 - u) + t[(i + 1) % n] * u)
        tot += amp
        amp *= 0.5
    return out / tot


def noise2(x, y, seed, octaves=3, perx=None):
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    out, amp, tot = np.zeros(x.shape), 1.0, 0.0
    for o in range(octaves):
        f = 2 ** o
        nx = 512 if perx is None else int(perx * f)
        t = rng(seed * 131 + o).uniform(-1, 1, (nx, 512))
        xx, yy = x * f, y * f
        i, j = np.floor(xx).astype(int), np.floor(yy).astype(int)
        u, v = xx - i, yy - j
        u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
        a = t[i % nx, j % 512] * (1 - u) + t[(i + 1) % nx, j % 512] * u
        b = t[i % nx, (j + 1) % 512] * (1 - u) + t[(i + 1) % nx, (j + 1) % 512] * u
        out += amp * (a * (1 - v) + b * v)
        tot += amp
        amp *= 0.5
    return out / tot


def gauss(a, sig, axis, wrap):
    r = int(3 * sig + 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
    k /= k.sum()
    p = np.pad(a, [(r, r) if i == axis else (0, 0) for i in range(a.ndim)], mode="wrap" if wrap else "edge")
    out = np.zeros_like(a)
    for i, w in enumerate(k):
        out += w * np.take(p, range(i, i + a.shape[axis]), axis=axis)
    return out


# ---------------------------------------------------------------- envelope
class Envelope:
    """Radius of the convex outline of a set of points, for each height and angle about the Z axis."""
    N = 256

    def __init__(self, pts, z0=0.0, z1=1.45, dz=0.01, band=0.013, sig=1.5):
        self.z = np.arange(z0, z1 + 1e-6, dz)
        self.dz, self.z0 = dz, z0
        th = np.arange(self.N) / self.N * 2 * np.pi
        d = np.c_[np.sin(th), -np.cos(th)]
        S = np.full((len(self.z), self.N), np.nan)
        for i, z in enumerate(self.z):
            p = pts[np.abs(pts[:, 2] - z) < band]
            if len(p) < 6:
                continue
            h = (p[:, :2] @ d.T).max(0)
            r = np.full(self.N, 9.0)
            for o in range(-60, 61, 2):
                a = o / self.N * 2 * np.pi
                r = np.minimum(r, np.roll(h, -o) / np.cos(a))
            S[i] = r
        ok = ~np.isnan(S[:, 0])
        for j in range(self.N):
            S[:, j] = np.interp(self.z, self.z[ok], S[ok, j])
        self.R = gauss(gauss(S, sig, 0, False), 1.5, 1, True)

    def copy(self):
        e = object.__new__(Envelope)
        e.__dict__.update(self.__dict__)
        e.R = self.R.copy()
        return e

    def hang(self, top=1.02, ease=0.0, flare=0.0, hem=0.0):
        """Below `top` a skirt hangs: the radius does not shrink from the hip to the hem, flare is added."""
        e = self.copy()
        i = np.searchsorted(e.z, top)
        run = e.R[i].copy()
        for k in range(i, -1, -1):
            run = np.maximum(run * 1.0, e.R[k])
            e.R[k] = run
        t = np.clip((0.86 - e.z) / (0.86 - hem), 0, 1)[:, None]
        e.R = gauss(e.R + ease + flare * t ** 1.15, 3, 0, False)
        return e

    def __call__(self, z, th):
        z, th = np.broadcast_arrays(np.asarray(z, float), np.asarray(th, float))
        f = np.clip((z - self.z0) / self.dz, 0, len(self.z) - 1.001)
        i = f.astype(int)
        u = f - i
        g = (th / (2 * np.pi) * self.N) % self.N
        j = g.astype(int) % self.N
        v = g - np.floor(g)
        j2 = (j + 1) % self.N
        R = self.R
        return (R[i, j] * (1 - v) + R[i, j2] * v) * (1 - u) + (R[i + 1, j] * (1 - v) + R[i + 1, j2] * v) * u

    def merge_points(self, pts, **kw):
        e = Envelope(pts, self.z0, self.z[-1], self.dz, **kw)
        e.R = np.maximum(e.R, self.R)
        return e


def polar(r, th, z):
    return np.stack([r * np.sin(th), -r * np.cos(th), np.broadcast_to(z, np.shape(r))], -1)


# ---------------------------------------------------------------- grids
def grid_faces(nu, nv, closed=False):
    """Vertices are stored row by row: index = j * nu + i. Row 0 is the top. Normals point outward."""
    i = np.arange(nu if closed else nu - 1)
    j = np.arange(nv - 1)
    J, I = np.meshgrid(j, i, indexing="ij")
    a = J * nu + I
    b = J * nu + (I + 1) % nu
    return np.stack([a + nu, b + nu, b, a], -1).reshape(-1, 4)


def grid_obj(name, P, U, V, closed=False, mats=None, matfun=None):
    """P (nv, nu, 3). U, V in metres. A closed ring repeats its first column, so the uv has a clean seam."""
    nv, nu = P.shape[:2]
    o = mesh_obj(name, P.reshape(-1, 3), grid_faces(nu, nv, closed))
    fa = grid_faces(nu, nv, closed)
    uv = np.stack([np.broadcast_to(U, (nv, nu)), np.broadcast_to(V, (nv, nu))], -1).reshape(-1, 2)
    luv = uv[fa].reshape(-1, 2)
    o.data.uv_layers.new(name="UVMap").data.foreach_set("uv", luv.astype(np.float32).ravel())
    o["nu"], o["nv"] = nu, nv
    return o


def set_mats(o, names, index=None):
    o.data.materials.clear()
    for n in names:
        o.data.materials.append(bpy.data.materials.get(n) or bpy.data.materials.new(n))
    if index is not None:
        o.data.polygons.foreach_set("material_index", np.asarray(index, np.int32))


def scale_uv(o, tiles):
    """uv in metres -> texture space. tiles: list by material index of (w, h) or a function(uv)->uv."""
    me = o.data
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[0].data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    mi = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("material_index", mi)
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", lt)
    lm = np.repeat(mi, lt)
    for k, t in enumerate(tiles):
        s = lm == k
        uv[s] = t(uv[s]) if callable(t) else uv[s] / np.array(t)
    me.uv_layers[0].data.foreach_set("uv", uv.ravel())


# ---------------------------------------------------------------- clipping
def clip(verts, faces, field, attrs=None):
    """Keep the part where field >= 0. New vertices are made on the zero line. attrs: (N,k) carried along."""
    A = np.asarray(verts, float) if attrs is None else np.c_[verts, attrs]
    f = np.asarray(field, float)
    f = np.where(np.abs(f) < 1e-7, 1e-7, f)
    new, cache, out = [], {}, []
    n = len(A)

    def cut(a, b):
        k = (a, b) if a < b else (b, a)
        if k not in cache:
            t = f[k[0]] / (f[k[0]] - f[k[1]])
            cache[k] = n + len(new)
            new.append(A[k[0]] * (1 - t) + A[k[1]] * t)
        return cache[k]
    for fa in faces:
        s = [f[i] > 0 for i in fa]
        if all(s):
            out.append(tuple(fa))
        elif any(s):
            r = []
            for i in range(len(fa)):
                a, b = fa[i], fa[(i + 1) % len(fa)]
                if s[i]:
                    r.append(a)
                if s[i] != s[(i + 1) % len(fa)]:
                    r.append(cut(a, b))
            if len(r) >= 3:
                out.append(tuple(r))
    A = np.vstack([A, np.array(new)]) if new else A
    used = np.unique(np.concatenate([np.array(x) for x in out]))
    m = np.full(len(A), -1)
    m[used] = np.arange(len(used))
    out = [tuple(m[list(x)]) for x in out]
    A = A[used]
    return (A[:, :3], out) if attrs is None else (A[:, :3], out, A[:, 3:])


def refine(v, faces, lab_col=None, A=None, smooth=2):
    """Split each face into quads. A: attributes carried along; column lab_col is a label (no blending)."""
    n = len(v)
    E = {}
    vs, at = [v], [A] if A is not None else None
    ed = []
    for f in faces:
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            k = (a, b) if a < b else (b, a)
            if k not in E:
                E[k] = n + len(ed)
                ed.append(k)
    ed = np.array(ed)
    nf = n + len(ed)
    out, fc, fa = [], [], []
    for q, f in enumerate(faces):
        c = nf + q
        fc.append(v[list(f)].mean(0))
        if A is not None:
            a = A[list(f)].mean(0)
            if lab_col is not None:
                a[lab_col] = A[f[0], lab_col]
            fa.append(a)
        for i in range(len(f)):
            p, b = f[i - 1], f[(i + 1) % len(f)]
            e1 = E[(p, f[i]) if p < f[i] else (f[i], p)]
            e2 = E[(f[i], b) if f[i] < b else (b, f[i])]
            out.append((f[i], e2, c, e1))
    V = np.vstack([v, v[ed].mean(1), np.array(fc)])
    V = laplace(V, out, smooth, 0.5)
    if A is None:
        return V, out
    m = A[ed].mean(1)
    if lab_col is not None:
        m[:, lab_col] = A[ed[:, 0], lab_col]
    return V, out, np.vstack([A, m, np.array(fa)])


def taut(P, N, it=80):
    """Pull the rows of a strip (nv, nu, 3) tight along its length: hollows are bridged."""
    for _ in range(it):
        a = 0.5 * (P[:-2] + P[2:])
        d = ((a - P[1:-1]) * N[1:-1, None]).sum(-1)
        P[1:-1] += N[1:-1, None] * np.maximum(d, 0)[..., None]
    return P


def vnormals(v, faces):
    n = np.zeros_like(v)
    for k in (3, 4, 5, 6, 7, 8):
        fa = np.array([f for f in faces if len(f) == k])
        if not len(fa):
            continue
        d1 = v[fa[:, 2]] - v[fa[:, 0]]
        d2 = v[fa[:, -1]] - v[fa[:, 1]]
        c = np.cross(d1, d2) if k > 3 else np.cross(v[fa[:, 1]] - v[fa[:, 0]], v[fa[:, 2]] - v[fa[:, 0]])
        for i in range(k):
            np.add.at(n, fa[:, i], c)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def edges_of(faces):
    e = {}
    for f in faces:
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            k = (a, b) if a < b else (b, a)
            e[k] = e.get(k, 0) + 1
    return e


def laplace(v, faces, it=5, lam=0.5, w=None, boundary=False):
    E = edges_of(faces)
    e = np.array(list(E))
    n = len(v)
    deg = np.maximum(np.bincount(e.ravel(), minlength=n), 1)[:, None]
    fix = np.zeros(n, bool)
    if not boundary:
        fix[np.array([k for k, c in E.items() if c == 1] or [(0, 0)]).ravel()] = True
    w = np.ones((n, 1)) if w is None else np.asarray(w, float).reshape(-1, 1)
    w = np.where(fix[:, None], 0, w) * lam
    v = v.copy()
    for _ in range(it):
        s = np.zeros_like(v)
        np.add.at(s, e[:, 0], v[e[:, 1]])
        np.add.at(s, e[:, 1], v[e[:, 0]])
        v += w * (s / deg - v)
    return v


def loops_of(faces):
    """Ordered boundary loops (lists of vertex ids)."""
    nxt = {}
    E = edges_of(faces)
    for f in faces:
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            if E[(a, b) if a < b else (b, a)] == 1:
                nxt.setdefault(a, []).append(b)
    out = []
    while nxt:
        a = next(iter(nxt))
        lp = [a]
        while True:
            b = nxt[lp[-1]].pop()
            if not nxt[lp[-1]]:
                del nxt[lp[-1]]
            if b == a or b not in nxt:
                if b != a:
                    lp.append(b)
                break
            lp.append(b)
        out.append(lp)
    return out


def obj_faces(o):
    return [tuple(p.vertices) for p in o.data.polygons]


def push_out(v, tree, d, normals=None, only=None):
    """Move points so that they are at least d outside the surface."""
    v = v.copy()
    ids = range(len(v)) if only is None else only
    for i in ids:
        h = tree.find_nearest(Vector(v[i]))
        if h[0] is None:
            continue
        loc, nn = np.array(h[0]), np.array(h[1])
        s = (v[i] - loc) @ nn
        if s < d and h[3] < 0.06:
            v[i] = v[i] + nn * (d - s)
    return v


# ---------------------------------------------------------------- cloth simulation
def make_collider(name, verts, faces, frames=None, start=1, end=30, dist=0.002, friction=8.0):
    """Static or moving collider. frames: list of vertex arrays for an animated body."""
    o = mesh_obj(name, verts if frames is None else frames[0], faces)
    if frames is not None and len(frames) > 1:
        o.shape_key_add(name="Basis")
        n = len(frames) - 1
        for k in range(1, len(frames)):
            sk = o.shape_key_add(name=f"k{k}")
            sk.data.foreach_set("co", np.asarray(frames[k], np.float32).ravel())
            t = lambda q: start + (end - start) * q / n
            for q, val in ((k - 1, 0.0), (k, 1.0), (k + 1, 0.0)):
                if q > n:
                    continue
                sk.value = val
                sk.keyframe_insert("value", frame=t(q))
        for fc in all_fcurves(o.data.shape_keys):
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    o.modifiers.new("col", "COLLISION")
    o.collision.thickness_outer = dist
    o.collision.thickness_inner = 0.02
    o.collision.cloth_friction = friction
    o.collision.damping = 0.4
    o.hide_render = True
    return o


def all_fcurves(idb):
    act = idb.animation_data.action
    try:
        return list(act.fcurves)
    except AttributeError:
        out = []
        for l in act.layers:
            for s in l.strips:
                for b in s.channelbags:
                    out += list(b.fcurves)
        return out


QUICK = bool(os.environ.get("QUICK"))


def simulate(o, colliders, frames=60, pin=None, mass=0.25, tension=15.0, shear=5.0, bend=0.4, air=1.0, selfc=True, dist=0.003,
             selfdist=0.003, quality=8, gravity=1.0, shrink=0.0, damping=5.0, log=True):
    """Blender cloth on object o. pin: weight per vertex (1 = fixed)."""
    import time
    import hashlib
    t0 = time.time()
    h = hashlib.sha1(repr((frames, mass, tension, shear, bend, air, selfc, dist, selfdist, quality, gravity, shrink, damping, QUICK)).encode())
    for a in [co(o), np.round(np.asarray(pin if pin is not None else 0, float), 3), np.array([len(p.vertices) for p in o.data.polygons])] + [co(x) for x in colliders]:
        h.update(np.ascontiguousarray(np.round(a, 5)).tobytes())
    for x in colliders:
        for kb in (x.data.shape_keys.key_blocks if x.data.shape_keys else []):
            a = np.empty(len(x.data.vertices) * 3, np.float32)
            kb.data.foreach_get("co", a)
            h.update(np.round(a, 5).tobytes())
    cf = os.path.join(WORK, "cache", h.hexdigest()[:20] + ".npy")
    if os.path.exists(cf):
        v = np.load(cf)
        set_co(o, v)
        print(f"SIM {o.name} from the cache")
        return v
    for x in bpy.data.objects:
        if x.type == "MESH" and any(m.type == "COLLISION" for m in x.modifiers):
            x.collision.use = x in colliders
    m = o.modifiers.new("cloth", "CLOTH")
    s, c = m.settings, m.collision_settings
    s.quality = quality
    s.mass = mass
    s.air_damping = air
    s.tension_stiffness = s.compression_stiffness = tension
    s.shear_stiffness = shear
    s.bending_stiffness = bend
    s.tension_damping = s.compression_damping = s.shear_damping = damping
    s.bending_damping = 0.5
    s.shrink_min = shrink
    s.effector_weights.gravity = gravity
    if pin is not None:
        g = o.vertex_groups.new(name="pin")
        pin = np.asarray(pin, float)
        for w in np.unique(np.round(pin, 2)):
            if w > 0:
                g.add(np.nonzero(np.round(pin, 2) == w)[0].tolist(), float(w), "REPLACE")
        s.vertex_group_mass = "pin"
        s.pin_stiffness = 1.0
    c.use_collision = True
    cc = bpy.data.collections.new("simcol")
    for x in colliders:
        cc.objects.link(x)
    c.collection = cc
    c.collision_quality = 4
    c.distance_min = dist
    c.use_self_collision = selfc
    c.self_distance_min = selfdist
    c.self_friction = 5
    sc = bpy.context.scene
    if QUICK:
        frames = 2
    sc.frame_start, sc.frame_end = 1, frames
    m.point_cache.frame_start, m.point_cache.frame_end = 1, frames
    for f in range(1, frames + 1):
        sc.frame_set(f)
    v = co(o, True)
    o.modifiers.remove(m)
    set_co(o, v)
    os.makedirs(os.path.dirname(cf), exist_ok=True)
    np.save(cf, v)
    if log:
        print(f"SIM {o.name} verts {len(v)} frames {frames} {time.time() - t0:.1f}s z {v[:, 2].min():.3f}..{v[:, 2].max():.3f} finite {np.isfinite(v).all()}")
    return v


def rim(o, thick=0.0016):
    """Give the cloth edge a visible thickness (rim faces only)."""
    m = o.modifiers.new("rim", "SOLIDIFY")
    m.thickness = thick
    m.offset = -1
    m.use_rim = True
    m.use_rim_only = True
    m.use_even_offset = False
    apply_mods(o)


# ---------------------------------------------------------------- strings that hang (position based dynamics)
class Relief:
    """The clothes seen from the front (depth) and from above (height). Strings that rest on this relief can never
    get below a layer of cloth, which happens with a nearest point test on thin double sided cloth."""

    def __init__(self, tree, body):
        self.body = body
        self.x = np.linspace(-0.22, 0.22, 177)
        self.y = np.linspace(-0.27, 0.17, 177)
        self.z = np.linspace(0.93, 1.41, 193)
        up, fw = Vector((0, 0, -1)), Vector((0, 1, 0))
        F = np.full((len(self.z), len(self.x)), 0.5)
        T = np.full((len(self.y), len(self.x)), 0.5)
        for j, x in enumerate(self.x):
            for i, z in enumerate(self.z):
                h = tree.ray_cast(Vector((x, -0.7, z)), fw)
                if h[0] is not None:
                    F[i, j] = h[0][1]
            for i, y in enumerate(self.y):
                h = tree.ray_cast(Vector((x, y, 1.425)), up)
                if h[0] is not None:
                    T[i, j] = h[0][2]
        self.F, self.T = gauss(gauss(F, 0.8, 0, False), 0.8, 1, False), gauss(gauss(T, 0.8, 0, False), 0.8, 1, False)
        self.Fz, self.Fx = np.gradient(gauss(gauss(F, 4, 0, False), 4, 1, False), self.z, self.x)

    @staticmethod
    def at(G, a, b, u, v):
        i = np.clip((u - a[0]) / (a[1] - a[0]), 0, len(a) - 1.001)
        j = np.clip((v - b[0]) / (b[1] - b[0]), 0, len(b) - 1.001)
        i0, j0 = i.astype(int), j.astype(int)
        s, t = i - i0, j - j0
        return (G[i0, j0] * (1 - t) + G[i0, j0 + 1] * t) * (1 - s) + (G[i0 + 1, j0] * (1 - t) + G[i0 + 1, j0 + 1] * t) * s

    def push(self, p, q, r, slide):
        dy = p[:, 1] - (self.at(self.F, self.z, self.x, p[:, 2], p[:, 0]) - r)
        dz = self.at(self.T, self.y, self.x, p[:, 1], p[:, 0]) + r - p[:, 2]
        ins = (dy > 0) & (dz > 0) & (p[:, 2] < 1.425)
        f = ins & (dy < dz)
        t = ins & ~f
        p[f, 1] -= dy[f]
        q[f, 1] = p[f, 1]
        p[t, 2] += dz[t]
        q[t, 2] = p[t, 2]
        q[ins] += (p[ins] - q[ins]) * slide
        for i in np.nonzero(p[:, 2] > 1.36)[0]:
            h = self.body.find_nearest(Vector(p[i]))
            loc, nn = np.array(h[0]), np.array(h[1])
            g = (p[i] - loc) @ nn
            if h[3] < 0.05 and g < r:
                p[i] += nn * (r - g)
                q[i] += (p[i] - q[i]) * slide

    def normal(self, p):
        a = np.c_[self.at(self.Fx, self.z, self.x, p[:, 2], p[:, 0]), -np.ones(len(p)), self.at(self.Fz, self.z, self.x, p[:, 2], p[:, 0])]
        a[:, 2] = np.minimum(a[:, 2], 1.2)
        b = np.c_[p[:, 0], p[:, 1] - 0.03, np.full(len(p), 0.10)]
        a, b = [k / np.linalg.norm(k, axis=1, keepdims=True) for k in (a, b)]
        w = np.clip((-0.05 - p[:, 1]) / 0.04, 0, 1)[:, None]
        n = a * w + b * (1 - w)
        n = 0.5 * n + 0.25 * np.roll(n, 1, 0) + 0.25 * np.roll(n, -1, 0)
        return n / np.linalg.norm(n, axis=1, keepdims=True)


def hang_loop(length, relief, r=0.004, back=(0, 0.062, 1.395), n=150, it=1400, front=-0.17, width=0.085, drop=None, pend=1.0, seed=1, slide=0.06):
    """A closed string around the neck that settles on the clothes. Returns (path, outward normals)."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    b = np.array(back)
    # first guess: a tilted loop with the right length
    lo, hi = 0.02, 1.2
    for _ in range(40):
        d = (lo + hi) / 2
        p = np.c_[width * np.sin(t) * (1 + 0.25 * np.sin(t / 2) ** 2), b[1] + (front - b[1]) * (1 - np.cos(t)) / 2, b[2] + 0.03 - d * ((1 - np.cos(t)) / 2) ** 1.6 + 0.02 * np.sin(t / 2) ** 2]
        L = np.linalg.norm(p - np.roll(p, 1, 0), axis=1).sum()
        lo, hi = (d, hi) if L < length else (lo, d)
    seg = length / n
    q = p.copy()
    p0 = p[0].copy()
    # the front of the string keeps an even U or V in the front view, so that it cannot fold or slide to one side
    c0 = (1 - np.cos(t)) / 2
    fw = np.clip((c0 - 0.12) / 0.25, 0, 1) * 0.35
    xt = p[:, 0] * (1 - (0.22 if pend >= 5 else 0.0) * c0)
    for k in range(it):
        vel = (p - q) * 0.97
        q = p.copy()
        p = p + vel + np.array([0, 0, -1.2e-5])
        for _ in range(6):
            for par in (0, 1):
                i = np.arange(par, n, 2)
                j = (i + 1) % n
                d = p[j] - p[i]
                l = np.linalg.norm(d, axis=1, keepdims=True)
                c = d * (1 - seg / np.maximum(l, 1e-9)) * 0.5
                p[i] += c
                p[j] -= c
        dx = fw * (xt - p[:, 0])
        p[:, 0] += dx
        q[:, 0] += dx
        # the string rests on the back of the neck and does not slide over the collar
        dx = 0.25 * (p0 - p[0])
        p[0] += dx
        q[0] += dx
        s = 0.12 * (0.5 * (np.roll(p, 1, 0) + np.roll(p, -1, 0)) - p)
        p += s
        relief.push(p, q, r, slide)
    p = 0.25 * np.roll(p, 1, 0) + 0.5 * p + 0.25 * np.roll(p, -1, 0)
    return p, relief.normal(p)


def from_parts(name, parts, xf=None):
    """Join ornament dicts into one object, one material slot for each material. xf: 4x4 matrix."""
    vs, fs, mi, mats, uvs, n = [], [], [], [], [], 0
    for p in parts:
        v = np.asarray(p["verts"], float)
        if p["mat"] not in mats:
            mats.append(p["mat"])
        k = mats.index(p["mat"])
        u = p.get("uv")
        u = np.asarray(u, float) if u is not None else None
        if u is None or len(u) != len(v):
            c = v - v.mean(0)
            u = np.c_[c[:, 0] + c[:, 1] * 0.5, c[:, 2]] / 0.05
        vs.append(v)
        uvs.append(u)
        fs += [tuple(int(i) + n for i in f) for f in p["faces"]]
        mi += [k] * len(p["faces"])
        n += len(v)
    v = np.concatenate(vs)
    if xf is not None:
        xf = np.asarray(xf, float)
        v = v @ xf[:3, :3].T + xf[:3, 3]
    o = mesh_obj(name, v, fs, uv=np.concatenate(uvs))
    set_mats(o, mats, mi)
    return o


def frame_at(pos, out, up=(0, 0, 1), scale=1.0):
    """Matrix that puts an ornament (front -Y, top +Z) at pos with its face to `out`."""
    out = np.asarray(out, float)
    out = out / np.linalg.norm(out)
    up = np.asarray(up, float)
    z = up - out * (up @ out)
    z /= np.linalg.norm(z)
    y = -out
    x = np.cross(y, z)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x * scale, y * scale, z * scale, pos
    return M


def join(name, objs):
    activate(objs[0])
    for x in objs[1:]:
        x.select_set(True)
    if len(objs) > 1:
        bpy.ops.object.join()
    objs[0].name = objs[0].data.name = name
    return objs[0]


def catmull(pts, n):
    """Smooth curve through points, n samples evenly spaced along the length."""
    p = np.asarray(pts, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(p) - 2):
        t = np.linspace(0, 1, 40, endpoint=False)[:, None]
        a, b, c, d = p[i - 1], p[i], p[i + 1], p[i + 2]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    q = np.vstack(out + [p[-2:-1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    x = np.linspace(0, s[-1], n)
    return np.c_[[np.interp(x, s, q[:, k]) for k in range(q.shape[1])]].T
