"""Builders that the three dresses share: figure, fitted upper garments, skirts, wound sashes, hair, shoes, jewellery placement."""
from drape import *
import body as B
import ornaments as O1
import ornaments2 as O2

PARTS = {}


def stand(out=0.25, fwd=0.16, curl=(26, 32, 36, 40, 14), **more):
    """A calm standing pose: arms hang a little away from the body, palms look to the thighs, fingers are closed and curved."""
    p = {"thigh.L": (0, 2.4, 0), "thigh.R": (0, -2.4, 0), "chest": (-1, 0, 0), "head": (5, 0, 0)}
    for s, g in (("L", 1), ("R", -1)):
        p["uarm." + s] = dict(dir=(out * g, 0.04, -1))
        p["farm." + s] = dict(dir=(0.04 * g, -fwd, -1), palm=(-1 * g, 0.35, 0), share=0.55)
        p["hand." + s] = dict(dir=(-0.10 * g, -fwd - 0.05, -1), palm=(-1 * g, 0.35, 0))
        p["curl." + s] = curl
    p.update(more)
    return p


def part(o, key, **meta):
    PARTS[key] = o
    o.name = o.data.name = key
    for k, v in meta.items():
        o[k] = v
    return o


class Fig:
    def __init__(self, pose, frames=9, cover=1.17):
        PARTS.clear()
        self.obj, self.info = B.build(pose, frames=frames)
        i = self.info
        self.lab = i["label"][: i["nfine"]]
        self.names = i["names"]
        self.faces = i["faces"]
        self.rest = i["fine"][0]
        self.final = i["fine"][-1]
        self.J = i["joints"]
        self.torso_ids = np.isin(self.lab, [self.names.index(k) for k in ("chest", "waist", "pelvis", "thigh.L", "thigh.R", "shin.L", "shin.R")])
        self.env = Envelope(self.final[self.torso_ids])
        ok = self.ids("chest", "waist", "pelvis", "head", "thigh")
        self.torso = mesh_obj("torso_only", self.final, [f for f in self.faces if all(ok[list(f)])])
        self.tree = BVHTree.FromPolygons(self.final.tolist(), self.faces)
        # below the neckline the figure wears a plain linen cover, as a museum mount does
        cov = self.ids("chest", "waist", "pelvis", "thigh")
        zf = np.array([self.final[p.vertices[0], 2] if p.vertices[0] < len(cov) else 9 for p in self.obj.data.polygons])
        k = np.array([p.vertices[0] < len(cov) and all(cov[list(p.vertices)]) for p in self.obj.data.polygons]) & (zf < cover)
        set_mats(self.obj, ["clay", "linen"], k.astype(int))
        part(self.obj, "mannequin")
        self.obj["H"] = i["mats"]["head"].ravel().tolist()
        self.col_anim = make_collider("col_body", None, self.faces, frames=i["fine"], start=1, end=34)
        self.cols = [self.col_anim]

    def ids(self, *names):
        out = []
        for n in names:
            out += [k for k, x in enumerate(self.names) if x == n or x.split(".")[0] == n]
        return np.isin(self.lab, out)

    def layer(self, *objs):
        """A static collider and a search tree from finished layers."""
        c = []
        for o in objs:
            v = co(o)
            c.append(make_collider("col_" + o.name, v, obj_faces(o)))
        self.cols += c
        return c


# ---------------------------------------------------------------- fitted upper garment
def fitted(fig, name, fields, ease, regions=("chest", "waist", "pelvis", "uarm", "farm"), smooth=6, frames=58, pinf=None, sim=None, mind=0.004, fine=True):
    """Cut a garment from the body surface. fields(rest, lab, fig) -> list of arrays (keep where >= 0).
    Returns a dict with the final and rest vertices, the faces and the labels."""
    ok = fig.ids(*regions)
    faces = [f for f in fig.faces if all(ok[list(f)])]
    used = np.unique(np.array([i for f in faces for i in f]))
    m = np.full(len(fig.rest), -1)
    m[used] = np.arange(len(used))
    faces = [tuple(m[list(f)]) for f in faces]
    v = fig.rest[used]
    lab = fig.lab[used]
    n0 = vnormals(fig.rest, fig.faces)[used]
    skin = v.copy()
    e = ease(v, lab, fig)
    tree = BVHTree.FromPolygons(fig.rest.tolist(), fig.faces)
    n = laplace(n0, faces, 6, boundary=True)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    g = v + n * e[:, None]
    g = laplace(g, faces, smooth, 0.5, boundary=True)
    g = push_out(g, tree, mind)
    A = np.c_[skin, lab]
    fl = fields(skin, lab, fig)
    while fl:
        g2, faces, A2 = clip(g, faces, fl[0], np.c_[A, np.stack(fl[1:], 1)] if len(fl) > 1 else A)
        g, A = g2, A2[:, :4]
        fl = [A2[:, 4 + k] for k in range(A2.shape[1] - 4)]
    lab = np.round(A[:, 3]).astype(int)
    skin = A[:, :3]
    if fine:
        g, faces, A = refine(g, faces, 3, A)
        skin, lab = A[:, :3], np.round(A[:, 3]).astype(int)
    o = mesh_obj(name, g, faces)
    pin = None if pinf is None else pinf(skin, lab, fig)
    v = simulate(o, [fig.col_anim], frames=frames, pin=pin, **(sim or {}))
    v = laplace(v, faces, 3, 0.4)
    v = push_out(v, fig.tree, 0.0022)
    bpy.data.objects.remove(o)
    return dict(v=v, rest=skin, faces=faces, lab=lab, fig=fig)


def arms(lab, fig):
    return np.isin(lab, [k for k, n in enumerate(fig.names) if n[:4] in ("uarm", "farm")])


def side_of(G, i):
    n = G["fig"].names[int(i)]
    return "sleeve_" + n[-1] if n[:4] in ("uarm", "farm", "hand") else "body"


def cut_parts(G, name, tile, mats, body_r=0.145, arm_r=0.052):
    """Split at the arm holes and make uvs: cylinder for the body, cylinder along the arm for the sleeves."""
    fig = G["fig"]
    J = fig.info["rest"]
    v, r, lab = G["v"], G["rest"], G["lab"]
    kinds = {}
    arm_ids = [i for i, n in enumerate(fig.names) if n[:4] in ("uarm", "farm", "hand")]
    isarm = np.isin(lab, arm_ids)
    sd = np.where(r[:, 0] > 0, "L", "R")
    Ja = np.array([J["uarm.L"], J["uarm.R"]])
    q0 = r - np.where((r[:, 0] > 0)[:, None], Ja[0], Ja[1])
    phi = np.abs(r[:, 0]) - abs(Ja[0][0]) + 0.012 - 0.30 * q0[:, 2]     # a clean plane for the arm hole
    for f in G["faces"]:
        l = list(f)
        near = np.abs(q0[l, 2]).max() < 0.075
        a = phi[l].mean() > 0 if near else isarm[l].mean() > 0.5
        k = "sleeve_" + sd[f[0]] if a else "body"
        kinds.setdefault(k, []).append(f)
    out = {}
    for k, fs in kinds.items():
        used = np.unique(np.array([i for f in fs for i in f]))
        m = np.full(len(v), -1)
        m[used] = np.arange(len(used))
        fs2 = [tuple(m[list(f)]) for f in fs]
        q = r[used]
        if k == "body":
            a = np.arctan2(q[:, 0], -(q[:, 1] - 0.0))
            t = q[:, 2]
            rad = body_r
        else:
            s = k[-1]
            A, Bp, C = J["uarm." + s], J["farm." + s], J["hand." + s]
            d1, d2 = Bp - A, C - Bp
            l1, l2 = np.linalg.norm(d1), np.linalg.norm(d2)
            t1 = (q - A) @ d1 / l1
            t2 = (q - Bp) @ d2 / l2
            w = smoothstep(-0.02, 0.02, t2)
            t = -(t1 * (1 - w) + (l1 + t2) * w)
            ax = (A + d1 / l1 * t1[:, None]) * (1 - w[:, None]) + (Bp + d2 / l2 * t2[:, None]) * w[:, None]
            c = q - ax
            e1 = np.array([1.0 if s == "L" else -1.0, 0, 0])
            a = np.arctan2(-c[:, 1], c @ e1)
            rad = arm_r
        L = []
        for f in fs2:
            aa = a[list(f)]
            aa = np.where(aa - aa[0] > np.pi, aa - 2 * np.pi, np.where(aa - aa[0] < -np.pi, aa + 2 * np.pi, aa))
            L.append(np.c_[aa * rad, t[list(f)]])
        o = mesh_obj(f"{name}_{k}", v[used], fs2, uv=np.concatenate(L) / np.array(tile))
        set_mats(o, mats)
        o["src"] = used.tolist()
        out[k] = o
    return out


def weld(o, d=1e-5):
    """Join the pieces of a garment at their seams, so that the shading is continuous."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=d)
    # small loose bits and single points that stand out of the cloth
    seen, small = set(), []
    for v in bm.verts:
        if v in seen:
            continue
        isl, todo = [], [v]
        seen.add(v)
        while todo:
            x = todo.pop()
            isl.append(x)
            for e in x.link_edges:
                y = e.other_vert(x)
                if y not in seen:
                    seen.add(y)
                    todo.append(y)
        if len(isl) < 250:
            small += isl
    bmesh.ops.delete(bm, geom=small, context="VERTS")
    moved = 0
    for _ in range(12):
        new = []
        for v in bm.verts:
            nb = [e.other_vert(v).co for e in v.link_edges]
            if len(nb) < 2:
                continue
            m = sum(nb, Vector()) / len(nb)
            if (v.co - m).length > (0.0075 if v.is_boundary else 0.0040):
                new.append((v, m))
        for v, m in new:
            v.co = v.co.lerp(m, 0.8)
        moved += len(new)
    print("WELD", o.name, "loose", len(small), "spikes", moved)
    bm.to_mesh(o.data)
    bm.free()
    return o


def glass_string(path, r, mat, sides=6, step=0.005):
    """A closed string of small glass beads. The beads come from the texture, the uv runs along the string."""
    p = np.vstack([path, path[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = int(s[-1] / step)
    x = np.linspace(0, s[-1], n + 1)
    c = np.c_[[np.interp(x, s, p[:, k]) for k in range(3)]].T
    c = gauss(c[:-1], 1.2, 0, True)
    t = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nor = np.zeros_like(c)
    a = np.cross(t[0], [0.3, 0.5, 0.8])
    for i in range(n):
        a = a - t[i] * (a @ t[i])
        a /= np.linalg.norm(a)
        nor[i] = a
    b = np.cross(t, nor)
    k = np.linspace(0, 2 * np.pi, sides + 1)
    c, nor, b = [np.vstack([q, q[:1]]) for q in (c, nor, b)]
    P = c[:, None] + r * (np.cos(k)[None, :, None] * nor[:, None] + np.sin(k)[None, :, None] * b[:, None])
    beads = max(4, round(s[-1] / (1.75 * r) / 4) * 4)
    uv = np.stack(np.broadcast_arrays((k / (2 * np.pi))[None], (np.linspace(0, beads / 4, n + 1))[:, None]), -1)
    m = sides + 1
    f = [(i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j) for i in range(n) for j in range(sides)]
    return dict(verts=P.reshape(-1, 3), faces=f, mat=mat, uv=uv.reshape(-1, 2))


def flap(G, field, off=0.003, fade=None):
    """A second layer (the crossing front panel): the part of the garment where field(rest) >= 0, lifted by off."""
    ids = np.array([side_of(G, i) == "body" for i in G["lab"]])
    fs = [f for f in G["faces"] if all(ids[list(f)])]
    n = vnormals(G["v"], G["faces"])
    f = field(G["rest"])
    lift = off * smoothstep(-0.01, 0.02, f + 0.012)[:, None]
    if fade is not None:
        lift = lift * np.maximum(fade(G["rest"]), 0.06)[:, None]
    v, fs, A = clip(G["v"] + n * lift, fs, f, np.c_[G["rest"], G["lab"]])
    return dict(v=v, rest=A[:, :3], faces=fs, lab=np.round(A[:, 3]).astype(int), fig=G["fig"])


def edge_path(G, sel, closed=None, step=0.006):
    """Boundary runs where sel(rest points) is true, as smooth paths."""
    out = []
    for lp in loops_of(G["faces"]):
        p, r = G["v"][lp], G["rest"][lp]
        k = sel(r)
        if k.all():
            out.append((p, True))
            continue
        if not k.any():
            continue
        s = int(np.argmin(k))
        k, p = np.roll(k, -s), np.roll(p, -s, 0)
        i = 0
        while i < len(k):
            if k[i]:
                j = i
                while j < len(k) and k[j]:
                    j += 1
                if j - i > 3:
                    out.append((p[i:j], False))
                i = j
            else:
                i += 1
    res = []
    for p, c in out:
        for _ in range(3):
            q = 0.25 * np.roll(p, 1, 0) + 0.5 * p + 0.25 * np.roll(p, -1, 0)
            if not c:
                q[0], q[-1] = p[0], p[-1]
            p = q
        d = np.linalg.norm(np.diff(np.vstack([p, p[:1]]) if c else p, axis=0), axis=1)
        s = np.r_[0, np.cumsum(d)]
        n = max(6, int(s[-1] / step))
        x = np.linspace(0, s[-1], n, endpoint=not c)
        pp = np.vstack([p, p[:1]]) if c else p
        res.append((np.c_[[np.interp(x, s, pp[:, k]) for k in range(3)]].T, c))
    return res


def piping(name, runs, radius, mat, sides=6):
    ps = [O1.sweep(p, radius, closed=c, sides=sides, mat=mat) for p, c in runs]
    ps = [q for x in ps for q in (x if isinstance(x, list) else [x])]
    return from_parts(name, ps)


# ---------------------------------------------------------------- skirts
def wrap_tube(name, env, ztop, zhem, th0, sweep, nu, nv, fold=None, spiral=0.004, lift=0.0, border=None, hemline=None, zmap=None):
    """A cloth wound around the figure. th0 = angle of the first edge, sweep = total angle (over 2 pi = overlap)."""
    q = np.linspace(0, 1, nu)
    th = th0 + q * sweep
    H = ztop - zhem
    if border:
        nb = max(2, round(nv * border / H))
        s = np.r_[np.linspace(0, H - border, nv - nb), np.linspace(H - border, H, nb + 1)[1:]]
    else:
        nb, s = 0, np.linspace(0, H, nv)
    T, S = np.meshgrid(th, s)
    Q = np.broadcast_to(q, T.shape)
    Z = ztop - S
    if hemline is not None:
        Z = ztop - S * (ztop - (zhem + hemline(T, Q))) / H
    r = env(Z, T) + lift + spiral * Q
    tang = 0.0
    if fold is not None:
        f = fold(Q, T, Z)
        if isinstance(f, tuple):
            f, tang = f
        r = r + f
    P = polar(r, T + tang / np.maximum(r, 0.05), Z)
    j = int(len(s) * 0.7)
    U = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[j], axis=0), axis=1))]
    o = grid_obj(name, P, U, -s[:, None])
    o["nb"] = nb
    o["H"] = H
    row = np.repeat(np.arange(len(s) - 1), nu - 1)
    return o, (row >= len(s) - 1 - nb).astype(int)


def one_cloth(name, env, ztop, hem, th0, sweep, nu, nv, border, fold, spiral=0.006, tile=(0.08, 0.08), btile=(0.16, 0.12), mats=("haku_ground", "haku_border")):
    """One long cloth wound around the figure. hem(T) = height of the lower edge, it can climb to the waist.
    The border keeps its width at right angles to the edge, so that a climbing edge shows as a diagonal band."""
    q = np.linspace(0, 1, nu)
    th = th0 + q * sweep
    zh = hem(th)
    r0 = env(np.maximum(zh, 0.2), th)
    slope = np.gradient(zh, th) / r0
    k = np.sqrt(1 + slope ** 2)
    nb = 9
    d = np.r_[np.linspace(0, border, nb + 1)]
    Zb = np.minimum(zh[None] + d[:, None] * k[None], ztop - 0.0005 * (nb - np.arange(nb + 1))[:, None])
    m = nv - nb
    t = np.linspace(0, 1, m + 1)[1:]
    Za = Zb[-1][None] + t[:, None] * np.maximum(ztop - Zb[-1], 0.0002 * m)[None]
    Z = np.vstack([Zb, Za])[::-1]
    T, S = np.meshgrid(th, np.linspace(0, 1, nv + 1))
    Q = np.broadcast_to(q, T.shape)
    r = env(Z, T) + spiral * Q
    f, tang = fold(Q, T, Z)
    r = r + f
    P = polar(r, T + tang / np.maximum(r, 0.05), Z)
    L = lambda row: np.r_[0, np.cumsum(np.linalg.norm(np.diff(row, axis=0), axis=1))]
    Ub, Ua = L(P[-1]), L(P[nv // 2])
    o = grid_obj(name, P, np.broadcast_to(Ua, T.shape), Z)
    row = np.repeat(np.arange(nv), nu - 1)
    mi = (row >= nv - nb).astype(int)
    fa = grid_faces(nu, nv + 1)
    j, i = np.divmod(fa, nu)
    dd = (nv - j) / nb
    ub = np.stack([Ub[i] / btile[0], 1 - np.clip(dd, 0.001, 0.999)], -1)
    ua = np.stack([Ua[i] / tile[0], Z.ravel()[fa] / tile[1]], -1)
    uv = np.where(mi[:, None, None] == 1, ub, ua)
    o.data.uv_layers[0].data.foreach_set("uv", uv.astype(np.float32).ravel())
    set_mats(o, list(mats), mi)
    return o


def cloth_end(name, cols, z0, z1, th0, w0, w1, mats, tile, border=0.0, btile=(0.16, 0.12), folds=3.2, amp=0.009, gap=0.005, nu=30, nv=54, pin=12, R=0.17):
    """The loose end of a sash: it comes out behind the upper edge, falls over the sash and hangs in folds."""
    tr = bvh(*cols)
    q = np.linspace(-0.5, 0.5, nu)
    s = np.linspace(0, 1, nv)
    P = np.zeros((nv, nu, 3))
    for i in range(nv):
        z = z0 + (z1 - z0) * s[i]
        w = w0 + (w1 - w0) * s[i] ** 0.8
        th = th0 + q * w / R
        for j in range(nu):
            d = np.array([math.sin(th[j]), -math.cos(th[j]), 0])
            h = tr.ray_cast(Vector(d * 0.6 + np.array([0, 0, z])), Vector(-d))
            r = np.linalg.norm(np.array(h[0])[:2]) if h[0] is not None else R
            f = np.abs(math.sin(math.pi * (q[j] * folds + 0.25 * s[i]))) ** 0.8
            P[i, j] = d * (r + (gap if s[i] > 0.045 else -0.002) + amp * f * (0.6 + 0.4 * s[i])) + np.array([0, 0, z])
    P = gauss(gauss(P, 2.0, 0, False), 0.7, 1, False)
    for i in range(1, nv):  # hang: never fall back under a bulge faster than the cloth can
        rr = np.hypot(P[i - 1, :, 0], P[i - 1, :, 1])
        r = np.hypot(P[i, :, 0], P[i, :, 1])
        P[i, :, :2] *= (np.maximum(r, rr - 0.0010) / r)[:, None] if s[i] > 0.05 else 1
    U = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[nv // 2], axis=0), axis=1))]
    H = z0 - z1
    o = grid_obj(name, P, U, -H * s[:, None])
    c = [make_collider(f"ce{i}", co(x), obj_faces(x)) for i, x in enumerate(cols)]
    pw = np.zeros((nv, nu))
    pw[:pin] = 1
    simulate(o, c, frames=30, pin=pw.ravel(), mass=0.2, bend=0.6, selfc=False)
    if border:
        er = int(nv * (1 - border / H))
        row = np.repeat(np.arange(nv - 1), nu - 1)
        set_mats(o, mats, (row >= er).astype(int))
        le = H * (1 - s[er])
        scale_uv(o, [tile, lambda uv: np.c_[uv[:, 0] / btile[0], 1 - np.clip((H + uv[:, 1]) / le, 0, 1) * 0.95]])
    else:
        set_mats(o, mats)
        scale_uv(o, [tile])
    rim(o, 0.0020)
    return o


def strip_uv(tile, H, width, vflip=False):
    """uv for a border strip at the lower end of a piece of height H: v = 1 at the hem."""
    def f(uv):
        d = (H + uv[:, 1]) / width
        return np.c_[uv[:, 0] / tile[0], np.clip(1 - d, 0.001, 0.999)]
    return f


def knife(K, amp, over=0.5, seed=3):
    """Knife pleats. Returns fold(Q,T,Z) -> (normal offset, tangent offset). amp(Z), K pleats over the sweep."""
    sx = np.array([0, .12, .3, .5, .62, .75, .88, 1.0])
    xs = np.array([0, .22, .62, 1.22, 1.18, .72, .78, 1.0])
    ns = np.array([0, .35, .75, 1.0, .78, .42, .12, 0.0])

    def fold(Q, T, Z, w):
        k = Q * K + 0.18 * noise1(Q * K * 0.35, seed)
        i = np.floor(k)
        p = k - i
        a = amp(Z) * (1 + 0.25 * noise1(i * 0.77 + 3, seed + 1))
        x = np.interp(p, sx, xs) - p
        return np.interp(p, sx, ns) * a, x * w * over
    return fold


# ---------------------------------------------------------------- sashes
def sash_env(fig, skirt=None, off=0.0125, top=1.12):
    """Radius for a sash that presses on the waist: the body plus the cloth below it, not more."""
    e = Envelope(fig.final[fig.torso_ids], sig=1.5)
    e.R = e.R + off
    if skirt is not None:
        k = Envelope(co(skirt), sig=1.0)
        w = 1 - smoothstep(0.965, 1.005, e.z)[:, None]
        e.R = np.maximum(e.R, (k.R + 0.0045) * w)
        e.R = gauss(e.R, 1.2, 0, False)
    return e


def press(o, env, z0, z1, gap=0.0035, soft=0.045, sided=True):
    """Press the cloth below a sash (z0..z1) inside it. Above z1 the cloth swells back to its own shape."""
    v = co(o)
    th = np.arctan2(v[:, 0], -v[:, 1])
    r = np.hypot(v[:, 0], v[:, 1])
    nn = laplace(vnormals(v, obj_faces(o)), obj_faces(o), 2, boundary=True)
    face = (nn[:, 0] * v[:, 0] + nn[:, 1] * v[:, 1]) / np.maximum(r * np.linalg.norm(nn, axis=1), 1e-9)      # not the inner side of a sleeve
    lim = env(np.clip(v[:, 2], z0, z1), th) - gap
    w = 1 - smoothstep(z1 - 0.004, z1 + soft, v[:, 2])
    k = (v[:, 2] > z0 - 0.02) & (np.abs(v[:, 0]) < 0.19) & (r < lim + 0.035) & ((face > 0.35) if sided else True)
    nr = np.where(k & (r > lim), lim + (r - lim) * (1 - w), r)
    v[:, :2] *= (nr / np.maximum(r, 1e-6))[:, None]
    set_co(o, v)


def wound(name, env, z1, z0, n, tile, mats, ease=0.0, nu=300, nv=34, tilt=0.010, seed=5, puff=0.004, over=0.40, fold=0.0042, nf=3.2, layer=0.0011, updown=1, gather=None, droop=0.0):
    """A long cloth wound tightly n times. Each turn has uneven folds that run around the waist and into each other."""
    H = z1 - z0
    h = H / (n - (n - 1) * over)
    objs = []
    th = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    for k in range(n):
        zc = z1 - h * (1 - over) * k - h / 2
        q = np.linspace(0, 1, nv)
        T, Q = np.meshgrid(th, q)
        ph = rng(seed + k).uniform(0, 6.28)
        g = T / (2 * np.pi)
        hh = h * (1 + 0.10 * noise1(g[0] * 4, seed + 31 * k, 2, per=4))[None, :]
        gt = 0.0 if gather is None else np.exp(-(((T - gather + np.pi) % (2 * np.pi) - np.pi) / 0.55) ** 2)
        hh = hh * (1 - 0.30 * gt)
        Z = zc + hh * (0.5 - Q) - droop * (0 if gather is None else np.cos(T - gather - np.pi) + 1) * (0.3 + 0.7 * (k + Q) / n) + tilt * np.sin(T + ph) + 0.35 * tilt * np.sin(2 * T + 2 * ph)
        body = np.sin(np.pi * np.clip(Q, 0, 1)) ** 0.5
        # folds: rounded ridges with sharp valleys, one fold is lost in each turn
        F = Q * nf + 0.55 * noise2(g * 5, Q * 1.2 + 9 * k, seed + 7 * k, 2, perx=5) + (1 if k % 2 else -1) * g
        rid = np.abs(np.sin(np.pi * F)) ** 0.75
        amp = fold * (0.55 + 0.45 * noise2(g * 6, Q * 2 + 3 * k, seed + 13 * k, 2, perx=6))
        amp = amp * (1 if gather is None else 0.70 + 0.8 * gt)
        F2 = Q * nf * 2.7 + 0.9 * noise2(g * 9, Q * 2 + 5 * k, seed + 17 * k, 2, perx=9) - g
        r = env(Z, T) + ease + layer * (k if updown > 0 else n - k) + body * (puff * 0.5 + amp * rid + 0.22 * fold * np.abs(np.sin(np.pi * F2)) ** 0.8)
        P = polar(r, T, Z)
        U = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[nv // 2], axis=0), axis=1))]
        o = grid_obj(f"{name}{k}", P, U, -(q[:, None] * h * 1.25), closed=True)
        me = o.data
        uv = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers[0].data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 4, 2)
        L = U[-1] + np.linalg.norm(P[nv // 2, 0] - P[nv // 2, -1])
        bad = uv[:, :, 0].max(1) - uv[:, :, 0].min(1) > L / 2
        x = uv[bad][:, :, 0]
        x[x < L / 2] += L
        uv[bad, :, 0] = x
        me.uv_layers[0].data.foreach_set("uv", uv.ravel())
        set_mats(o, mats)
        scale_uv(o, [tile])
        rim(o, 0.0022)
        objs.append(o)
    return join(name, objs)


# ---------------------------------------------------------------- hair
def head_tools(fig):
    H = fig.info["mats"]["head"]
    Hi = np.linalg.inv(H)
    ids = fig.ids("head") | fig.ids("chest")
    v = (np.c_[fig.final, np.ones(len(fig.final))] @ Hi.T)[:, :3]
    fs = [f for f in fig.faces if all(ids[list(f)])]
    tree = BVHTree.FromPolygons(v.tolist(), fs)
    C = np.array([0, -0.030, 1.545])

    def hit(d, off=0.0):
        d = np.asarray(d, float)
        d = d / np.linalg.norm(d)
        h = tree.ray_cast(Vector(C + d * 0.35), Vector(-d))
        p = np.array(h[0]) if h[0] is not None else C + d * 0.09
        return p + d * off
    up = lambda p: (np.c_[np.atleast_2d(p), np.ones(len(np.atleast_2d(p)))] @ H.T)[:, :3]
    return C, hit, up, H, v, fs


def lock(path, nor, w, h, sec=7, taper=(0.25, 0.35)):
    """One combed lock: a half round ribbon along a path."""
    n = len(path)
    t = np.gradient(path, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    b = np.cross(t, nor)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    s = np.linspace(0, 1, n)
    k = taper[0] + (1 - taper[0]) * smoothstep(0, 0.22, s)
    k *= taper[1] + (1 - taper[1]) * (1 - smoothstep(0.72, 1, s))
    a = np.linspace(0, np.pi, sec)
    off = np.cos(a)[None, :, None] * b[:, None] * (w * k)[:, None, None] + (np.sin(a) ** 0.8)[None, :, None] * nor[:, None] * (h * (0.4 + 0.6 * k))[:, None, None]
    P = path[:, None] + off
    f = grid_faces(sec, n)
    L = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    uv = np.stack(np.broadcast_arrays((a / np.pi * w * 2)[None, :], (s * L)[:, None]), -1).reshape(-1, 2)
    return P.reshape(-1, 3), f, uv


def merge_locks(name, locks, tile=(0.05, 0.12), mat="hair"):
    vs, fs, us, n = [], [], [], 0
    for v, f, u in locks:
        vs.append(v)
        fs.append(np.asarray(f) + n)
        us.append(u + rng(n + 1).uniform(0, 1, 2))
        n += len(v)
    o = mesh_obj(name, np.concatenate(vs), np.concatenate(fs), uv=np.concatenate(us) / np.array(tile))
    set_mats(o, [mat])
    me = o.data
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    return o


def hair(fig, bun=(0.0, 0.90, -0.12), bun_r=(0.052, 0.040, 0.046), style="bun", nlock=34, seed=4):
    C, hit, up, H, hv, hf = head_tools(fig)
    R = rng(seed)
    P0 = np.array([0, 0.748, 0.664])
    d = hv - C
    dn = d / np.linalg.norm(d, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip(dn @ P0, -1, 1)))

    def inside(dn):
        """Degrees behind the hairline (negative in front of it)."""
        dn = np.atleast_2d(dn)
        ang = np.degrees(np.arccos(np.clip(dn @ P0, -1, 1)))
        fr = smoothstep(0.05, -0.15, dn[:, 1])
        return 97 + fr * (9.5 * np.exp(-(dn[:, 0] / 0.58) ** 4) + 9.0 * np.exp(-((np.abs(dn[:, 0]) - 0.86) / 0.13) ** 2)) - ang
    rise = lambda f: 0.0012 + 0.0062 * smoothstep(0, 26, f)
    fld = inside(dn) + 0.8 * noise1(np.arctan2(dn[:, 0], dn[:, 1]) * 4 + 40, 3)
    fld = np.where((np.abs(d[:, 0]) > 0.066) & (d[:, 1] < 0.012) & (d[:, 2] < 0.0), -5, fld)
    n = vnormals(hv, hf)
    cv, cf = clip(hv + n * rise(fld)[:, None], hf, fld)
    cap = mesh_obj("cap", up(cv), cf, uv=np.c_[cv[:, 0], cv[:, 1]] / 0.05)
    set_mats(cap, ["hair"])
    locks = []
    bd = np.array(bun, float)
    bd /= np.linalg.norm(bd)
    for s in (1, -1):
        for i in range(nlock):
            f = i / (nlock - 1)
            a = math.radians(33 + 99 * f)
            d0 = np.array([0.012 * s, -math.cos(a), math.sin(a)])
            zm = 0.03 + 1.05 * f ** 1.05
            dm = np.array([s * (1.0 - 0.45 * f ** 2), -0.42 + 0.75 * f, zm])
            dm /= np.linalg.norm(dm)
            d1 = bd + np.array([s * 0.33 * (1 - f) ** 0.7 + s * 0.02, 0, -0.30 + 0.66 * f])
            d1 /= np.linalg.norm(d1)
            t = np.linspace(0, 1, 26)[:, None]
            D = (1 - t) ** 2 * d0 + 2 * t * (1 - t) * dm * 1.35 + t ** 2 * d1
            D /= np.linalg.norm(D, axis=1, keepdims=True)
            jit = 0.0008 * R.uniform(-1, 1)
            p = np.array([hit(x, float(rise(inside(x)[0])) + 0.0006 + jit + 0.003 * f * math.sin(math.pi * min(1, q * 1.15))) for x, q in zip(D, t[:, 0])])
            for _ in range(3):
                p[1:-1] = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
            wd = 0.0060 + 0.0016 * R.uniform(-1, 1) + 0.002 * (1 - f)
            locks.append(lock(up(p), D @ H[:3, :3].T, wd, 0.0034 + 0.001 * R.uniform(-1, 1), taper=(0.35, 0.5)))
    bc = hit(bd, bun_r[1] * 0.62)
    if style == "bun":
        # frame of the bun: y axis = outwards
        y = bd
        x = np.cross(y, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        z = np.cross(x, y)
        F = np.stack([x, y, z], 1)
        for k in range(15):
            ph = k / 15 * 2 * np.pi
            t = np.linspace(0, 1, 30)
            pa = np.radians(138 - 126 * t)
            az = ph + 2.5 * t ** 1.1
            dirs = np.c_[np.sin(pa) * np.cos(az), np.cos(pa), np.sin(pa) * np.sin(az)]
            p = bc + (dirs * np.array(bun_r)) @ F.T
            nn = (dirs / np.array(bun_r)) @ F.T
            nn /= np.linalg.norm(nn, axis=1, keepdims=True)
            w = 0.0125 * (0.25 + 0.75 * np.sin(pa))
            v, f, u = lock(up(p), nn @ H[:3, :3].T, 1.0, 0.0065, taper=(0.8, 0.5))
            v, f, u = lock2(up(p), nn @ H[:3, :3].T, w, 0.0065)
            locks.append((v, f, u))
        th, ph = np.meshgrid(np.pi * np.linspace(0.0, 0.994, 24) ** 1.4 + 0.02, np.linspace(0, 2 * np.pi, 25), indexing="ij")
        S = np.stack([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)], -1).reshape(-1, 3)
        # the tip rises between the ends of the locks and closes the coil
        tip = 0.985 + 0.150 * np.exp(-(th / 0.42) ** 4)
        core = bc + (S * tip.reshape(-1, 1) * np.array(bun_r)) @ F.T
        locks.append((up(core), grid_faces(25, 24), np.c_[ph.ravel() * 0.02, th.ravel() * 0.04]))
    o = merge_locks("locks", locks)
    o = join("hair", [cap, o])
    part(o, "hair")
    return dict(center=up(C)[0], bun=up(bc)[0], bun_dir=bd @ H[:3, :3].T, hit=lambda d, off=0.0: up(hit(d, off))[0], H=H)


def lock2(path, nor, w, h, sec=7):
    n = len(path)
    t = np.gradient(path, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    b = np.cross(t, nor)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    a = np.linspace(0, np.pi, sec)
    P = path[:, None] + np.cos(a)[None, :, None] * b[:, None] * np.asarray(w)[:, None, None] + (np.sin(a) ** 0.8)[None, :, None] * nor[:, None] * h
    s = np.linspace(0, 1, n)
    uv = np.stack(np.broadcast_arrays((a / np.pi * 0.02)[None, :], (s * 0.14)[:, None]), -1).reshape(-1, 2)
    return P.reshape(-1, 3), grid_faces(sec, n), uv


# ---------------------------------------------------------------- shoes
def slippers(fig, mat="leather_red", trim="gold_piping", key="slippers", boot=None, toe_up=0.010):
    """Closed shoes: sections along the foot make one smooth last, then the opening is cut."""
    objs, runs = [], []
    # the foot inside the shoe is a little smaller than the shoe
    skin = PARTS["mannequin"]
    mv = co(skin)
    nf = len(fig.final)
    w = fig.ids("foot") * (1 - smoothstep(0.045, 0.075, fig.final[:, 2]))
    mv[:nf] -= vnormals(fig.final, fig.faces) * (0.0050 * w)[:, None]
    set_co(skin, mv)
    for s in "LR":
        tip = mv[:nf][fig.ids("foot." + s)]
        fy = tip[:, 1].min()
        k = np.nonzero(fig.ids("foot." + s))[0]
        mv[k, 1] += 0.012 * smoothstep(fy + 0.11, fy + 0.03, mv[k, 1])
        mv[k, 2] -= 0.004 * smoothstep(fy + 0.09, fy + 0.03, mv[k, 1]) * smoothstep(0.004, 0.02, mv[k, 2])
        set_co(skin, mv)
        ok = fig.ids("foot." + s, "shin." + s)
        v = fig.final[ok]
        low = v[v[:, 2] < 0.075]
        flat = low[low[:, 2] < 0.035][:, :2]
        c0 = flat.mean(0)
        u, sv, vt = np.linalg.svd(flat - c0, full_matrices=False)
        ax = vt[0] if vt[0][1] < 0 else -vt[0]
        la = np.array([-ax[1], ax[0]])
        x, y, z = (low[:, :2] - c0) @ ax, (low[:, :2] - c0) @ la, low[:, 2]
        x0, x1 = x[z < 0.05].min() - 0.004, x.max() + 0.022
        ns, na = 64, 40
        ts = np.linspace(0, 1, ns) ** 0.9
        X = x0 + (x1 - x0) * ts
        lo, hi, top = np.zeros(ns), np.zeros(ns), np.zeros(ns)
        for i, a in enumerate(X):
            k = np.abs(x - np.clip(a, x0 + 0.012, x1 - 0.022)) < 0.010
            lo[i], hi[i], top[i] = y[k].min(), y[k].max(), z[k].max()
        lo, hi, top = [gauss(q, 3.0, 0, False) for q in (lo, hi, top)]
        # round heel and pointed round toe
        e = np.minimum(1, np.sqrt(np.clip(1 - (1 - np.clip((X - x0) / 0.035, 0, 1)) ** 2, 0, 1)))
        e *= np.sqrt(np.clip(1 - (1 - np.clip((x1 - X) / 0.066, 0, 1)) ** 2.4, 0, 1))
        mid, hw = (lo + hi) / 2, (hi - lo) / 2 + 0.0035
        hw = np.maximum(hw * e, 0.0008)
        tt = (X - x0) / (x1 - x0)
        hgt = np.minimum(top + 0.005, 0.080)
        hgt = np.where(tt > 0.62, np.maximum(hgt, 0.030), hgt) * np.sqrt(np.clip(1 - (1 - np.clip((x1 - X) / 0.050, 0, 1)) ** 2.2, 0, 1)) + 0.004
        rise = toe_up * smoothstep(0.80, 1.0, tt)
        an = np.linspace(0, np.pi, na)
        P = np.zeros((na, ns, 3))
        for j, a in enumerate(an):
            w = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.62 * hw
            h = np.sin(a) ** 0.80 * hgt + rise
            P[j, :, :2] = c0 + X[:, None] * ax + (mid + w)[:, None] * la
            P[j, :, 2] = h + 0.001
        cut = (0.052 if boot is None else 0.074) - P[..., 2]
        vamp = tt[None] - (0.60 if boot is None else 0.30)
        f = np.maximum(cut + 0.018 * smoothstep(0.25, 0.0, tt)[None] - 0.014 * smoothstep(0.30, 0.6, tt)[None], vamp * 0.5)
        A = np.stack(np.broadcast_arrays(tt[None], np.linspace(0, 1, na)[:, None], P[..., 2]), -1).reshape(-1, 3)
        g, fs, A = clip(P.reshape(-1, 3), [tuple(q) for q in grid_faces(ns, na)], f.ravel(), A)
        o = mesh_obj("sl" + s, g, fs, uv=np.c_[g[:, 0], g[:, 1]] / 0.1)
        nn = vnormals(g, fs)
        if (nn * (g - np.r_[c0, 0.02])).sum() < 0:
            o.data.flip_normals()
        set_mats(o, [mat])
        G = dict(v=g, rest=A, faces=fs)
        runs += edge_path(G, lambda r: (r[:, 1] > 0.02) & (r[:, 1] < 0.98) & (r[:, 0] > 0.004) & (r[:, 0] < 0.97), step=0.005)
        rim(o, 0.0022)
        objs.append(o)
        if boot:
            ff = [q for q in fig.faces if all(ok[list(q)])]
            used = np.unique(np.array([i for q in ff for i in q]))
            m = np.full(len(fig.final), -1)
            m[used] = np.arange(len(used))
            ff = [tuple(m[list(q)]) for q in ff]
            vv = fig.final[used]
            gg = vv + laplace(vnormals(fig.final, fig.faces)[used], ff, 8, boundary=True) * 0.009
            gg = laplace(gg, ff, 10, 0.5, boundary=True)
            gg, ff = clip(gg, ff, np.minimum(boot - vv[:, 2], vv[:, 2] - 0.050))
            sh = mesh_obj("sh" + s, gg, ff, uv=gg[:, [0, 2]] / 0.1)
            set_mats(sh, [mat])
            objs.append(sh)
        # sole
        side = np.vstack([np.c_[X, mid + hw + 0.0016], np.c_[X, mid - hw - 0.0016][::-1]])
        rs = np.r_[rise, rise[::-1]]
        out = c0 + side[:, :1] * ax + side[:, 1:] * la
        n = len(out)
        cc = c0 + ((x0 + x1) / 2) * ax
        vs = np.concatenate([np.c_[cc + (out - cc) * k, z + rs] for k, z in ((0.965, -0.0050), (0.995, -0.0035), (1.0, 0.0), (0.985, 0.0030))])
        qf = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(3) for i in range(n)]
        for j in (0, 3):
            for i in range(ns - 1):
                q = (j * n + i, j * n + i + 1, j * n + n - 2 - i, j * n + n - 1 - i)
                qf.append(q if j else q[::-1])
        so = mesh_obj("so" + s, vs, qf, uv=vs[:, :2] / 0.1)
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(so.data)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(so.data)
        bm.free()
        set_mats(so, ["sole"])
        objs.append(so)
    objs.append(piping("slp", runs, 0.0016, trim))
    return part(join(key, objs), key)


def face_lines(fig, hr):
    """Closed lash lines and quiet brows, drawn as thin raised lines like on a carved figure."""
    H = hr["H"]
    up = lambda p: (np.c_[p, np.ones(len(p))] @ H.T)[:, :3]
    ps = []
    for sg in (1, -1):
        c = np.array([0.0329 * sg, -0.1210, 1.5344])
        az = np.radians(np.linspace(-26, 45, 26)) * sg
        q = np.linspace(-1, 1, 26)
        el = np.radians(-21 + 7.0 * q ** 2 + 2.0 * q)
        d = np.c_[np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)]
        p = up(c + d * 0.05)
        cw = up(c[None])[0]
        r = []
        for w in p:
            dd = w - cw
            h = fig.tree.ray_cast(Vector(cw + dd / np.linalg.norm(dd) * 0.05), Vector(-dd / np.linalg.norm(dd)))
            r.append(np.array(h[0]) + dd / np.linalg.norm(dd) * 0.0001)
        r = gauss(np.array(r), 1.2, 0, False)
        ps += taper_line(r, 0.00085, "lash")
        x = np.linspace(0.0135, 0.0520, 30)
        t = (x - 0.0135) / 0.0385
        zb = 1.5515 + 0.0085 * np.sin(np.pi * np.clip(t * 0.78 + 0.02, 0, 1)) - 0.002 * t ** 3
        q = up(np.c_[x * sg, np.full(30, -0.3), zb])
        f = up(np.c_[x * sg, np.full(30, 0.0), zb]) - q
        r = np.array([np.array(fig.tree.ray_cast(Vector(a), Vector(b / np.linalg.norm(b)))[0]) for a, b in zip(q, f)])
        ps += taper_line(gauss(r, 1.5, 0, False), 0.0016, "brow", flat=0.35)
    return from_parts("face", ps)


def taper_line(p, r, mat, flat=0.7):
    n = len(p)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nor = np.tile([0, -1.0, 0], (n, 1))
    nor -= t * (nor * t).sum(1, keepdims=True)
    nor /= np.linalg.norm(nor, axis=1, keepdims=True)
    b = np.cross(t, nor)
    w = r * np.clip(np.sin(np.pi * np.linspace(0.03, 0.97, n)), 0, 1) ** 0.6
    a = np.linspace(0, 2 * np.pi, 7, endpoint=False)
    P = p[:, None] + np.cos(a)[None, :, None] * b[:, None] * w[:, None, None] + np.sin(a)[None, :, None] * nor[:, None] * (w * flat)[:, None, None]
    f = [(i * 7 + j, i * 7 + (j + 1) % 7, (i + 1) * 7 + (j + 1) % 7, (i + 1) * 7 + j) for i in range(n - 1) for j in range(7)]
    return [dict(verts=P.reshape(-1, 3), faces=f, mat=mat)]


def fringe(name, P, d, length, mats, r=0.0006, seed=3):
    """Loose threads at a cloth edge. P: points on the edge, d: direction."""
    R = rng(seed)
    ps = []
    for i, p in enumerate(P):
        e = unit(np.asarray(d) + R.normal(0, 0.06, 3))
        q = np.array([p + e * length * s * R.uniform(0.98, 1.0) + R.normal(0, 0.0006, 3) * s for s in np.linspace(0, 1, 5)])
        x = O1.sweep(q, r, closed=False, sides=4, mat=mats[i % len(mats)])
        ps += x if isinstance(x, list) else [x]
    return from_parts(name, ps)


# ---------------------------------------------------------------- jewellery placement
def tree_of(*objs):
    return bvh(*objs)


def ring_on_limb(fig, a, b, t, gap=0.0015, tilt=(0, 0, 0)):
    """Matrix function for rings on a limb: f(r) puts a ring of inner radius r close around the limb at the fraction t."""
    A, Bp = fig.J[a], fig.J[b]
    ax = unit(Bp - A)
    c = A + (Bp - A) * t
    ok = fig.ids(a, b)
    d = fig.final - c
    h = d @ ax
    k = ok & (np.abs(h) < 0.007) & (np.linalg.norm(d - h[:, None] * ax, axis=1) < 0.08)
    M = limb_matrix(c, unit(ax + np.array(tilt)))
    q = d[k] @ M[:3, :3]
    lo, hi = q[:, :2].min(0), q[:, :2].max(0)
    M[:3, 3] = c + M[:3, :2] @ ((lo + hi) / 2)
    rx, ry = (hi - lo) / 2 + gap
    r = (rx + ry) / 2

    def f():
        N = M.copy()
        N[:3, 0] *= rx / r
        N[:3, 1] *= ry / r
        return N
    return r, f()


def unit(x):
    return np.asarray(x, float) / max(np.linalg.norm(x), 1e-12)


def limb_matrix(c, ax, fwd=(0, -1, 0)):
    z = unit(ax)
    if z[2] < 0:
        z = -z
    y = -np.asarray(fwd, float)
    y = y - z * (y @ z)
    y /= np.linalg.norm(y)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = np.cross(y, z), y, z, c
    return M


def ear(fig, s, hr):
    """Lobe point of the ear."""
    H = fig.info["mats"]["head"]
    p = np.array([0.0795 if s == "L" else -0.0795, -0.052, 1.487, 1.0])
    return (H @ p)[:3]


def tika(fig, hr, r=0.0055):
    p = hr["hit"]((0, -1, 0.16), 0.0)
    q = hr["hit"]((0, -1, 0.10), 0.0)
    c = (p + q) / 2
    up = p - q
    n = np.cross(np.array([1.0, 0, 0]), up)
    n = n / np.linalg.norm(n)
    if n[1] > 0:
        n = -n
    d = O1.lathe([(0.0001, 0.0014), (r * 0.7, 0.0012), (r, 0.0004), (r, -0.001)], 20, mat="tika_red")
    d = d if isinstance(d, list) else [d]
    M = np.eye(4)
    M[:3, 2] = n
    M[:3, 0] = (1, 0, 0)
    M[:3, 1] = np.cross(n, (1, 0, 0))
    M[:3, 3] = c + n * 0.0006
    return part(from_parts("tika", d, M), "tika")


def ribbon(path, nor, w, thick=0.0012):
    """A flat cloth ribbon along a path, with two sides."""
    n = len(path)
    t = np.gradient(path, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    b = np.cross(t, nor)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
    m = np.cross(b, t)
    w = np.broadcast_to(w, n)[:, None]
    prof = [(-1, 0), (-0.9, 1), (0, 1.35), (0.9, 1), (1, 0), (0.9, -1), (0, -0.65), (-0.9, -1)]
    P = np.stack([path + b * w * a + m * thick * c for a, c in prof], 1)
    k = len(prof)
    f = [(i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j) for i in range(n - 1) for j in range(k)]
    f += [tuple(range(k - 1, -1, -1)), tuple((n - 1) * k + j for j in range(k))]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    uv = np.stack(np.broadcast_arrays(np.array([a for a, _ in prof])[None, :] * w, s[:, None]), -1).reshape(-1, 2)
    return dict(verts=P.reshape(-1, 3), faces=f, mat="", uv=uv / 0.1)


def tie_bow(pos, out, size, mat, seed=0):
    """A small cloth tie: two loops, a knot and two tails."""
    M = frame_at(pos, out)
    R = rng(seed)
    ps = []
    nor = np.tile([0, -1.0, 0.25], (30, 1))
    for s in (1, -1):
        L = size * R.uniform(0.9, 1.1)
        c = catmull([(0, -0.004, 0), (s * L * 0.42, -0.007, 0.20 * L), (s * L * 0.92, -0.006, 0.02 * L), (s * L * 0.86, -0.004, -0.30 * L), (s * L * 0.36, -0.004, -0.16 * L), (0, -0.004, -0.002)], 30)
        ps.append(ribbon(c, nor, size * 0.10))
        d = R.uniform(-0.1, 0.1)
        c = catmull([(0, -0.004, -0.001), (s * L * 0.16, -0.005, -0.55 * L), (s * L * (0.30 + d), -0.003, -1.3 * L), (s * L * (0.26 + d), -0.003, -2.1 * L * R.uniform(0.9, 1.1))], 30)
        ps.append(ribbon(c, nor, np.linspace(size * 0.08, size * 0.13, 30)))
    k = O1.uv_sphere(size * 0.17, 12, 8, mat)
    for x in (k if isinstance(k, list) else [k]):
        ps.append(dict(x, verts=np.asarray(x["verts"]) * np.array([1, 0.8, 1]) + np.array([0, -0.004, 0])))
    ps = [dict(p, mat=mat) for p in ps]
    return from_parts("tie", ps, M)


def collar(G, sel, h, lean, mat, tile, name, trim=None, tr=0.0016):
    """A stand collar from the neck edge."""
    runs = edge_path(G, sel, step=0.005)
    p, closed = max(runs, key=lambda x: len(x[0]))
    c = p.mean(0)
    d = p - c
    d[:, 2] = 0
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    hh = h(p) if callable(h) else np.full(len(p), h)
    q = np.linspace(0, 1, 6)[:, None, None]
    P = p[None] + np.array([0, 0, 1.0]) * q * hh[None, :, None] - d[None] * lean * (q ** 1.3) + d[None] * 0.0015
    if closed:
        P = np.concatenate([P, P[:, :1]], 1)
    P = P[::-1]
    U = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[0], axis=0), axis=1))]
    o = grid_obj(name, P, U, -np.linspace(0, 1, 6)[:, None] * 0.025)
    n = vnormals(P.reshape(-1, 3), grid_faces(P.shape[1], 6)).reshape(6, -1, 3)[3]
    if (n[: len(d)] * d).sum() < 0:
        o.data.flip_normals()
    set_mats(o, [mat])
    scale_uv(o, [tile])
    top = P[0][:-1] if closed else P[0]
    rim(o, 0.002)
    out = [o]
    if trim:
        out.append(piping(name + "_t", [(top, closed)], tr, trim))
    return out


def braid(fig, pts, clothes, r0=0.0115, n=340, turns=11, mat="hair", keep=0.004):
    """Three strand braid along control points, pushed off the clothes. Returns (objects, end point, direction)."""
    c = catmull(pts, n)
    tr = bvh(*clothes)
    for _ in range(8):
        c = push_out(c, tr, r0 * 1.0 + keep)
        c[1:-1] = 0.25 * c[:-2] + 0.5 * c[1:-1] + 0.25 * c[2:]
    nor = np.array([np.array(tr.find_nearest(Vector(p))[1]) for p in c])
    nor = gauss(nor, 14, 0, False)
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nor -= t * (nor * t).sum(1, keepdims=True)
    nor /= np.linalg.norm(nor, axis=1, keepdims=True)
    b = np.cross(t, nor)
    s = np.linspace(0, 1, n)
    size = r0 * (1.0 - 0.45 * s ** 1.5)
    ps = []
    for k in range(3):
        ph = 2 * np.pi * (turns * s + k / 3)
        x = np.sin(ph) * size * 1.05
        y = np.sin(2 * ph) * size * 0.55
        p = c + b * x[:, None] + nor * y[:, None]
        tt = np.gradient(p, axis=0)
        tt /= np.linalg.norm(tt, axis=1, keepdims=True)
        n1 = nor - tt * (nor * tt).sum(1, keepdims=True)
        n1 /= np.linalg.norm(n1, axis=1, keepdims=True)
        b1 = np.cross(tt, n1)
        sec = 11
        a = np.linspace(0, 2 * np.pi, sec, endpoint=False)
        groove = 1 + 0.10 * np.cos(4 * a)
        P = p[:, None] + (np.cos(a) * groove)[None, :, None] * b1[:, None] * (size * 0.95)[:, None, None] + (np.sin(a) * groove)[None, :, None] * n1[:, None] * (size * 0.72)[:, None, None]
        f = [(i * sec + j, i * sec + (j + 1) % sec, (i + 1) * sec + (j + 1) % sec, (i + 1) * sec + j) for i in range(n - 1) for j in range(sec)]
        L = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        uv = np.stack(np.broadcast_arrays((a / (2 * np.pi) * 0.05)[None, :], (s * L)[:, None]), -1).reshape(-1, 2) / np.array([0.05, 0.12])
        ps.append(dict(verts=P.reshape(-1, 3), faces=f, mat=mat, uv=uv))
    o = from_parts("braid", ps)
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(o.data)
    bm.free()
    return o, c, nor


def tassel(top, d, length, r, mat="thread_red", cap="gold", n=26, seed=2):
    """A thread tassel that hangs from `top` along d."""
    R = rng(seed)
    d = np.asarray(d, float) / np.linalg.norm(d)
    ps = []
    for i in range(n):
        a = i * 2.39996
        q = math.sqrt((i + 0.5) / n)
        off = np.array([math.cos(a) * q, math.sin(a) * q, 0]) * r
        p = np.array([top + d * length * s * R.uniform(0.97, 1.0) + off * (0.45 + 0.75 * s ** 0.6) for s in np.linspace(0, 1, 8)])
        x = O1.sweep(p, r * 0.17, closed=False, sides=5, mat=mat)
        ps += x if isinstance(x, list) else [x]
    k = O1.lathe([(0.0002, 0.008), (r * 0.55, 0.007), (r * 0.8, 0.002), (r * 0.72, -0.002), (r * 0.8, -0.006), (0.0002, -0.007)], 14, mat=cap)
    k = k if isinstance(k, list) else [k]
    M = np.eye(4)
    M[:3, 3] = top
    for x in k:
        ps.append(dict(x, verts=np.asarray(x["verts"]) + top))
    return from_parts("tassel", ps)


# ---------------------------------------------------------------- finish
def ao_and_ground(samples=24, strength=0.85, dist=0.35):
    """Shift the figure to z = 0 and bake the ambient occlusion in the colour attribute Col."""
    import time
    t0 = time.time()
    zmin = min(co(o)[:, 2].min() for o in PARTS.values())
    for o in PARTS.values():
        v = co(o)
        v[:, 2] -= zmin
        set_co(o, v)
        if o.name == "mannequin":
            H = np.array(o["H"]).reshape(4, 4)
            H[2, 3] -= zmin
            o["H"] = H.ravel().tolist()
        o.hide_render = False
        a = o.data.color_attributes.get("Col")
        if a:
            o.data.color_attributes.remove(a)
        o.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        o.data.color_attributes.active_color = o.data.color_attributes["Col"]
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = samples
    w = bpy.data.worlds.get("W") or bpy.data.worlds.new("W")
    sc.world = w
    w.light_settings.distance = dist
    fl = mesh_obj("aofloor", [(-3, -3, 0), (3, -3, 0), (3, 3, 0), (-3, 3, 0)], [(0, 1, 2, 3)])
    sc.render.bake.target = "VERTEX_COLORS"
    for o in PARTS.values():
        activate(o)
        bpy.ops.object.bake(type="AO")
        n = len(o.data.vertices)
        a = np.empty(n * 4, np.float32)
        o.data.color_attributes["Col"].data.foreach_get("color", a)
        a = a.reshape(-1, 4)
        x = np.clip(a[:, 0], 0, 1)
        E = np.empty(len(o.data.edges) * 2, np.int32)
        o.data.edges.foreach_get("vertices", E)
        E = E.reshape(-1, 2)
        deg = np.maximum(np.bincount(E.ravel(), minlength=n), 1)
        for _ in range(2):
            s = np.bincount(E[:, 0], x[E[:, 1]], n) + np.bincount(E[:, 1], x[E[:, 0]], n)
            x = 0.5 * x + 0.5 * s / deg
        x = 1 - strength * (1 - x ** 0.9)
        a[:, :3] = x[:, None]
        if o.name == "mannequin":
            a[:, :3] *= lips(o)
        a[:, 3] = 1
        o.data.color_attributes["Col"].data.foreach_set("color", a.ravel())
    bpy.data.objects.remove(fl)
    print(f"AO {time.time() - t0:.1f}s")


def lips(o):
    """A soft warm tint on the lips of the figure."""
    H = np.array(o["H"]).reshape(4, 4)
    v = (np.c_[co(o), np.ones(len(o.data.vertices))] @ np.linalg.inv(H).T)[:, :3]
    z = v[:, 2] - 1.4675 - 1.2 * v[:, 0] ** 2
    lim = np.where(z > 0, 0.0098, 0.0118) * np.sqrt(np.clip(1 - (np.abs(v[:, 0]) / 0.0245) ** 2, 0, 1))
    w = smoothstep(1.12, 0.80, np.abs(z) / np.maximum(lim, 1e-5)) * (v[:, 1] < -0.13)
    return 1 - w[:, None] * np.array([0.03, 0.27, 0.27])


def report():
    t = 0
    for k, o in PARTS.items():
        o.data.calc_loop_triangles()
        n = len(o.data.loop_triangles)
        t += n
        print(f"PART {k:22s} tris {n:7d} mats {[m.name for m in o.data.materials]}")
    print("TOTAL", t)


def add_face(fig, hr):
    m = PARTS.pop("mannequin")
    H = list(m["H"])
    f = face_lines(fig, hr)
    o = part(join("mannequin", [m, f]), "mannequin")
    o["H"] = H


def finish(key, views=None, res=(640, 960), samples=40, previews=True):
    import materials as MT
    MT.skin(key)
    for x in list(bpy.data.objects):
        if x not in PARTS.values() and x.type == "MESH":
            bpy.data.objects.remove(x)
    ao_and_ground()
    MT.cycles(sorted({m.name for o in PARTS.values() for m in o.data.materials}), os.path.join(WORK, "tex"))
    report()
    out = os.path.join(WORK, "build")
    os.makedirs(out, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, key + ".blend"), compress=True)
    if previews:
        views = views or [dict(az=0), dict(az=-38), dict(az=150), dict(az=-14, target=(0, 0, 1.30), dist=1.75)]
        ps = turn(f"/tmp/{key}", views, res=res, samples=samples)
        sheet(ps, os.path.join(out, key + "_sheet.jpg"))
