"""Bakkhu: sleeveless brocade robe, cream silk blouse, striped pangden, coral, turquoise and silver of the high valleys."""
from garments import *

POSE = stand(out=0.32, head=(5, 0, 0), fwd=0.20)
Z = [0.90, 1.02, 1.09, 1.15, 1.20, 1.27, 1.34, 1.40, 1.50]
XL = [-0.150, -0.118, -0.082, -0.040, 0.000, 0.030, 0.052, 0.066, 0.070]      # edge of the left (upper) panel
xl = lambda z: np.interp(z, Z, XL)
xr = lambda z: np.interp(z, [0.9, 1.14, 1.20, 1.27, 1.34, 1.40, 1.50], [-0.12, -0.03, 0.000, 0.030, 0.052, 0.066, 0.070])


def main():
    fig = Fig(POSE)

    # ---- inner blouse
    def fields(r, lab, fig):
        x, y, z = r.T
        w = smoothstep(-0.03, 0.03, y)
        nf = np.maximum(np.abs(x) / 0.048 - 1, (1.27 + np.abs(x) * 1.6 - z) / 0.05) * 0.05
        nb = 1.412 - z
        neck = nf * (1 - w) + nb * w
        c = np.full(len(r), 1.0)
        for s in "LR":
            A, Bp = fig.info["rest"]["farm." + s], fig.info["rest"]["hand." + s]
            d = Bp - A
            c = np.where(lab == fig.names.index("farm." + s), 0.90 - (r - A) @ d / (d @ d), c)
        return [np.where(arms(lab, fig), 1.0, z - 0.97), neck, c * 0.2]

    def ease(r, lab, fig):
        e = np.full(len(r), 0.005)
        for s in "LR":
            A, Bp = fig.info["rest"]["farm." + s], fig.info["rest"]["hand." + s]
            d = Bp - A
            t = np.clip((r - A) @ d / (d @ d), 0, 1)
            e = np.where(lab == fig.names.index("uarm." + s), 0.015, e)
            e = np.where(lab == fig.names.index("farm." + s), 0.017 + 0.017 * t, e)
        return e
    pin = lambda r, lab, fig: ((r[:, 2] < 1.03) | ((r[:, 2] > 1.355) & (np.abs(r[:, 0]) < 0.10))).astype(float) * np.isin(lab, [fig.names.index(k) for k in ("chest", "waist", "pelvis")])
    G = fitted(fig, "blouse", fields, ease, smooth=9, pinf=pin, sim=dict(mass=0.16, bend=0.4, tension=14, shrink=-0.03, selfc=False))
    ps = cut_parts(G, "blouse", (0.16, 0.16), ["silk_cream"])
    # turned-back cuffs of the same silk
    n = vnormals(G["v"], G["faces"])
    J = fig.info["rest"]
    t = np.full(len(G["rest"]), -1.0)
    for s in "LR":
        A, Bp = J["farm." + s], J["hand." + s]
        d = Bp - A
        t = np.where(G["lab"] == fig.names.index("farm." + s), (G["rest"] - A) @ d / (d @ d), t)

    cv, cf, ca = clip(G["v"] + n * 0.0042, G["faces"], (t - 0.665) * 0.2, np.c_[G["rest"], G["lab"]])
    ang = np.arctan2(ca[:, 1] + 0.03, np.abs(ca[:, 0]) - 0.31) * 0.055
    L = []
    for f in cf:
        a = ang[list(f)]
        a = np.where(a - a[0] > 0.17, a - 0.3456, np.where(a - a[0] < -0.17, a + 0.3456, a))
        L.append(np.c_[a, ca[list(f), 2]])
    cu = mesh_obj("cuffs", cv, cf, uv=np.concatenate(L) / 0.16)
    set_mats(cu, ["silk_cream"])
    rim(cu, 0.0042)
    part(cu, "cuffs")
    blouse = part(weld(join("blouse", list(ps.values()))), "blouse")

    # ---- robe, upper part
    ids = fig.ids("chest", "waist", "pelvis") | (fig.ids("uarm") & (fig.rest[:, 2] > 1.232))
    sh = np.array([J["uarm.L"], J["uarm.R"]])
    faces = [f for f in fig.faces if all(ids[list(f)])]
    used = np.unique(np.array([i for f in faces for i in f]))
    m = np.full(len(fig.final), -1)
    m[used] = np.arange(len(used))
    faces = [tuple(m[list(f)]) for f in faces]
    r = fig.rest[used]
    v = fig.final[used]
    nn = laplace(vnormals(fig.final, fig.faces)[used], faces, 8, boundary=True)
    nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    g = laplace(v + nn * 0.013, faces, 12, 0.5)
    trb = bvh(blouse, fig.obj)
    g = push_out(g, trb, 0.0045)
    g = laplace(g, faces, 3, 0.5, boundary=True)
    g = push_out(g, trb, 0.004)
    front = lambda q: 1 - smoothstep(-0.03, 0.03, q[:, 1])

    # the collar of the blouse shows inside the opening: the robe edge lies outside of it, and meets the edge line at the waist
    band = lambda z: np.interp(z, [1.00, 1.06, 1.13, 1.22, 1.32, 1.42], [0.012, 0.017, 0.027, 0.034, 0.038, 0.036])

    def neck(q):
        x, y, z = q.T
        w = front(q)
        f = np.maximum(-xr(z) - band(z) * 1.16 - x, x - xl(z) - band(z) * 1.16)
        return f * w + (1.380 - z) * (1 - w)
    arm_f = lambda q: np.interp(q[:, 2], [1.15, 1.205, 1.235, 1.27, 1.32, 1.36, 1.42], [0.30, 0.20, 0.139, 0.137, 0.142, 0.148, 0.150]) - np.abs(q[:, 0])
    f1 = np.minimum(r[:, 2] - 0.965, arm_f(r))
    g1, fc, A = clip(g, faces, f1, r)
    g1, fc, A = clip(g1, fc, neck(A), A)
    R0 = dict(v=g1, rest=A, faces=fc, lab=np.zeros(len(g1), int), fig=fig)
    base = mesh_obj("rb", g1, fc, uv=np.concatenate([uvtop(A[list(f)]) for f in fc]) / 0.195)
    set_mats(base, ["brocade_blue"])
    # the left panel goes over the right one
    g2, fc2, A2 = clip(g, faces, f1, r)
    nb = vnormals(g2, fc2)
    lf = np.minimum(A2[:, 0] - xl(A2[:, 2]) - band(A2[:, 2]) * 1.16, 0.0 - A2[:, 1])
    lift = 0.0066 * smoothstep(0.0, 0.06, -A2[:, 1]) + 0.0004
    g2, fc2, A2 = clip(g2 + nb * lift[:, None], fc2, lf, A2)
    R1 = dict(v=g2, rest=A2, faces=fc2)
    pan = mesh_obj("rp", g2, fc2, uv=np.concatenate([uvtop(A2[list(f)]) for f in fc2]) / 0.195)
    set_mats(pan, ["brocade_blue"])
    rim(base, 0.0030)
    rim(pan, 0.0034)
    lead = edge_path(R1, lambda q: (np.abs(q[:, 0] - xl(q[:, 2]) - band(q[:, 2]) * 1.16) < 0.004) & (q[:, 1] < 0))
    lead += edge_path(R0, lambda q: (q[:, 2] > 1.20) & (np.abs(q[:, 0]) < 0.125))
    arm = edge_path(R0, lambda q: np.abs(q[:, 0]) > 0.105)
    arm = [(p, c) for p, c in arm if p[:, 2].mean() > 1.1]

    # ---- collar band of the blouse, folded over the robe edge
    cl, rims = [], []
    for up, src, fa, rr in ((0, g, faces, r), (1, g, faces, r)):
        z = rr[:, 2]
        w = front(rr)
        if up:
            e = rr[:, 0] - xl(z)
        else:
            e = -xr(z) - rr[:, 0]
        e = e * 0.86
        back = 1.405 - z
        d = e * w + back * (1 - w)
        side = rr[:, 0] if up else -rr[:, 0]
        # the band is as wide as a hand at the neck and gets narrow to the waist
        wz = band(z) + 0.010
        keep = np.minimum(np.minimum(d, wz - d), 0.122 - np.abs(rr[:, 0]))
        if not up:
            keep = np.minimum(keep, np.where(rr[:, 1] < 0, (xl(z) + 0.004 - rr[:, 0]) * 0.86, 1))
        half = np.where(rr[:, 1] < 0.0, 1.0, side + 0.0002)
        low = (z - (1.030 if up else 1.10))
        nb = vnormals(src, fa)
        off = 0.0030 if up else -0.0022
        off = np.where(rr[:, 1] < 0, off, off * 0.3)
        q, fq, Aq = clip(src + nb * np.asarray(off)[:, None], fa, keep, np.c_[rr, half, low, d])
        q, fq, Aq = clip(q, fq, Aq[:, 3], Aq)
        q, fq, Aq = clip(q, fq, Aq[:, 4], Aq)
        o = mesh_obj("cl", q, fq, uv=np.c_[Aq[:, 2] * 1.0, Aq[:, 5]] / 0.16)
        set_mats(o, ["silk_cream"])
        ep = edge_path(dict(v=q, rest=Aq[:, :3], faces=fq), lambda r: r[:, 2] > -9)
        rims += [p for p, _ in ep]
        cl.append(piping("ce", ep, 0.0011, "silk_cream"))
        rim(o, 0.0046)
        cl.append(o)
    collar = part(join("collar", cl), "collar")
    # the gold line of the robe stops where the folded collar covers it
    tc, rims = bvh(collar), np.concatenate(rims)

    def bare(paths):
        out = []
        for p, closed in paths:
            k = np.array([tc.find_nearest(Vector(q))[3] < 0.0065 and np.linalg.norm(rims - q, axis=1).min() > 0.0055 and q[2] > 1.28 for q in p])
            if not k.any():
                out.append((p, closed))
                continue
            i = np.flatnonzero(~k)
            out += [(p[s], False) for s in np.split(i, np.flatnonzero(np.diff(i) > 1) + 1) if len(s) > 5]
        print("PIPING", [len(p) for p, _ in paths], "->", [len(p) for p, _ in out])
        return out
    robe_top = part(join("robe_top", [base, pan, piping("lp", bare(lead), 0.0018, "gold_piping"), piping("ap", arm, 0.0017, "gold_piping")]), "robe_top")

    # ---- robe, lower part
    tp = co(robe_top)
    pts = np.concatenate([tp[tp[:, 2] < 1.12], fig.final[fig.torso_ids]])
    env = Envelope(pts, sig=2).hang(1.02, 0.004, 0.060, 0.03)

    def fold(Q, T, ZZ):
        g = smoothstep(1.0, 0.25, ZZ)
        b = np.exp(-(((T % (2 * np.pi)) - np.pi) / 0.55) ** 2)
        a = (0.003 + 0.016 * g) * (0.5 + 0.5 * np.sin(2 * np.pi * (Q * 7 + 0.8 * noise1(Q * 5, 9)))) ** 1.7 * 1.2 * (0.6 + 0.4 * noise1(Q * 5, 2))
        return a + b * g * 0.016 * (0.5 + 0.5 * np.sin(T * 10)) + 0.003 * noise2(T * 1.2, ZZ * 4, 5, 2)
    sk, mi = wrap_tube("robe", env, 1.045, 0.030, -0.10, -(2 * np.pi + 1.35), 280, 100, fold, spiral=0.006, hemline=lambda T, Q: 0.014 * smoothstep(0.88, 1.0, Q))
    sk.data.flip_normals()
    zz = co(sk)[:, 2]
    simulate(sk, [fig.col_anim], frames=40, pin=smoothstep(0.93, 0.97, zz), mass=0.45, bend=4.0, tension=22, shear=9, selfc=False, dist=0.004)
    set_mats(sk, ["brocade_blue"])
    scale_uv(sk, [(0.195, 0.195)])
    sv = co(sk).reshape(sk["nv"], sk["nu"], 3)
    # the free edge of the wrap at the wearer's right side has a gold line
    robe = part(sk, "robe")
    edge = piping("re", [(gauss(sv[2:, -1], 1.0, 0, False), False)], 0.0017, "gold_piping")
    rim(sk, 0.0026)

    # ---- belt and apron
    eb = sash_env(fig, robe, off=0.0190)
    belt = wound("belt", eb, 1.075, 1.000, 2, (0.195, 0.195), ["brocade_blue"], tilt=0.004, over=0.55, seed=31, fold=0.0030, nf=1.7)
    press(robe_top, eb, 0.99, 1.072)
    press(PARTS["collar"], eb, 0.99, 1.072, gap=0.002, sided=False)
    press(blouse, eb, 0.98, 1.072, gap=0.006)
    tb = bvh(belt)
    d = np.array([-0.80, -0.60, 0])
    h = tb.ray_cast(Vector(d * 0.6 + np.array([0, 0, 1.040])), Vector(-d))
    tie = tie_bow(np.array(h[0]), d, 0.052, "brocade_blue", 4)
    robe = part(join("robe", [robe, edge]), "robe")
    part(join("belt", [belt, tie]), "belt")
    pangden(fig, robe, belt)
    hr = hair(fig, bun=(0.0, 0.94, 0.05), bun_r=(0.050, 0.040, 0.046))
    jewellery(fig, hr)
    add_face(fig, hr)
    slippers(fig, "felt_dark", "gold_piping", boot=0.16, key="boots")
    finish("bakkhu")


def uvtop(q):
    """Around the waist the pattern follows the angle, above the chest it is flat, so that it keeps its shape on the shoulder."""
    x, y, z = q.T
    back = y.mean() > 0.01
    a = np.arctan2(x, -y)
    if back:
        a = np.where(a < 0, a + 2 * np.pi, a)
    w = smoothstep(1.22, 1.31, z)
    u = a * 0.145 * (1 - w) + ((np.pi * 0.145 - x) if back else x) * w
    return np.c_[u, z - 0.8 * np.abs(y - 0.01)]


def uvcyl(q):
    a = np.arctan2(q[:, 0], -q[:, 1])
    a = np.where(a - a[0] > np.pi, a - 2 * np.pi, np.where(a - a[0] < -np.pi, a + 2 * np.pi, a))
    return np.c_[a * 0.145, q[:, 2]]


def pangden(fig, robe, belt):
    tr = bvh(robe, belt)
    W2, H, top = 0.245, 0.70, 1.030
    nu, nv = 96, 120
    x = np.linspace(-W2, W2, nu)
    s = np.linspace(0, H, nv)
    ev = Envelope(np.concatenate([co(robe), co(belt)]), sig=3).hang(1.02, 0.007, 0.0, 0.2)
    P = np.zeros((nv, nu, 3))
    for i in range(nv):
        z = top - s[i]
        th = np.linspace(-2.2, 2.2, 400)
        r = ev(np.full(400, z), th) + 0.004
        p = polar(r, th, np.full(400, z))
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        l -= np.interp(0, th, l)
        P[i] = np.c_[[np.interp(x, l, p[:, k]) for k in range(3)]].T
        g = smoothstep(0.1, H, s[i])
        rad = P[i] / np.linalg.norm(P[i][:, :2], axis=1, keepdims=True)
        rad[:, 2] = 0
        P[i] += rad * (0.004 + 0.013 * smoothstep(0.03, 0.5, s[i]) * ((0.5 + 0.5 * np.sin(x / W2 * 6.5 + 0.8 + 0.5 * s[i])) ** 1.5 * (0.65 + 0.35 * np.sin(x / W2 * 2.3 + 2))))[:, None]
    o = grid_obj("pangden", P, x, -s[:, None])
    c = [make_collider("p1", co(robe), obj_faces(robe)), make_collider("p2", co(belt), obj_faces(belt))]
    pin = np.zeros((nv, nu))
    pin[:9] = 1
    simulate(o, c, frames=36, pin=pin.ravel(), mass=0.4, bend=3.5, tension=25, shear=10, selfc=False)
    v = co(o).reshape(nv, nu, 3)
    set_mats(o, ["pangden"])
    scale_uv(o, [lambda uv: np.c_[(uv[:, 0] + W2) / (2 * W2) * 0.998 + 0.001, 1 + uv[:, 1] / H * 0.998 - 0.001]])
    nor = vnormals(v.reshape(-1, 3), grid_faces(nu, nv))
    rim(o, 0.0026)
    # corner triangles
    cs = []
    X, S = np.meshgrid(x, s)
    f = grid_faces(nu, nv)
    for sg in (1, -1):
        fld = 0.115 - (W2 - sg * X) - np.maximum(S - 0.020, 0) * 0.95
        q, fq, A = clip(v.reshape(-1, 3) + nor * 0.0022, [tuple(k) for k in f], np.minimum(fld, S - 0.001).ravel(), np.c_[X.ravel(), S.ravel(), S.ravel()])
        t = mesh_obj("tri", q, fq, uv=np.c_[A[:, 0], -A[:, 1]] / 0.12)
        set_mats(t, ["apron_corner"])
        G = dict(v=q, rest=A, faces=fq)
        cs += [t, piping("tp", edge_path(G, lambda r: r[:, 0] > -9), 0.0011, "gold_piping")]
    part(join("pangden_corners", cs), "pangden_corners")
    part(o, "pangden")


def jewellery(fig, hr):
    names = ("mannequin", "blouse", "robe_top", "collar", "belt", "pangden")
    tr = bvh(*[PARTS[k] for k in names])
    rl = Relief(tr, bvh(PARTS["mannequin"]))
    p, n = hang_loop(0.84, rl, r=0.0085, pend=6, width=0.078, n=170, it=1300)
    k = int(np.argmin(p[:, 2]))
    p, n = np.roll(p, -k, 0), np.roll(n, -k, 0)
    pat = [("round", 0.0072, 0.0125, "coral"), ("disc_spacer", 0.0050, 0.0026, "gold"), ("barrel", 0.0068, 0.0145, "turquoise"), ("disc_spacer", 0.0050, 0.0026, "gold"),
           ("round", 0.0072, 0.0125, "coral"), ("disc_spacer", 0.0046, 0.0026, "gold"), ("dzi_barrel", 0.0066, 0.0260, "dzi"), ("disc_spacer", 0.0046, 0.0026, "gold")]
    part(from_parts("coral_string", O1.bead_strand(p, n, pat, True)), "coral_string")
    out = unit(n[0] * np.array([1, 1, 0.1])) + np.array([0, -1.6, 0])
    part(from_parts("ghau", O2.ghau2(0.066), frame_at(p[0] + n[0] * 0.003, out)), "ghau")
    p, n = hang_loop(0.62, rl, r=0.0065, pend=1, width=0.070, n=150, it=1100)
    pat = [("round", 0.0042, 0.0080, "pearl")] * 5 + [("round", 0.0056, 0.0105, "coral")]
    part(from_parts("pearl_string", O1.bead_strand(p, n, pat, True)), "pearl_string")
    # buckle and chains
    h = tr.ray_cast(Vector((0, -0.6, 1.018)), Vector((0, 1, 0)))
    c = np.array(h[0])
    part(from_parts("kyetig", O1.kyetig(0.115), frame_at(c + np.array([0, -0.003, 0.004]), (0, -1, 0.0))), "kyetig")
    h = tr.ray_cast(Vector((0.35, -0.42, 1.005)), Vector((-0.64, 0.77, 0)))
    c = np.array(h[0])
    part(from_parts("belt_chains", O1.silver_chain_set(0.11, 0.075), frame_at(c + np.array([0.004, -0.005, 0]), (0.64, -0.77, 0))), "belt_chains")
    es = [from_parts("m" + s, O1.ear_turq(0.0135), frame_at(ear(fig, s, hr), (0.5 if s == "L" else -0.5, -1, 0))) for s in "LR"]
    part(join("earrings", es), "earrings")
    bs = []
    for s in "LR":
        r, M = ring_on_limb(fig, "farm." + s, "hand." + s, 1.0, gap=0.002)
        bs.append(from_parts("b" + s, O1.silver_bangle(r), M))
    part(join("bangles", bs), "bangles")


if __name__ == "__main__":
    main()
