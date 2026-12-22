"""Gunyu Cholo: red velvet chaubandi cholo, floral wrap skirt, yellow patuka and the gold and glass of the hills."""
from garments import *

POSE = stand(head=(5, 0, 5), **{"farm.R": dict(dir=(0.02, -0.30, -1), palm=(1, 0.35, 0), share=0.55)})
# the free edge of the wearer's right front panel: from the right side of the neck, across the chest, down the left side
ZE = [0.96, 1.05, 1.12, 1.17, 1.21, 1.25, 1.29, 1.325, 1.36, 1.40, 1.45]
XE = [0.119, 0.117, 0.110, 0.095, 0.076, 0.052, 0.025, -0.002, -0.030, -0.056, -0.060]
# the neck edge of the left panel, below the right one
XU = [-0.120, -0.110, -0.100, -0.090, -0.078, -0.060, -0.036, -0.008, 0.026, 0.056, 0.060]


def main():
    fig = Fig(POSE)
    J = fig.info["rest"]

    def fields(r, lab, fig):
        x, y, z = r.T
        hem = z - 0.975
        w = smoothstep(-0.035, 0.03, y)
        nf = np.maximum(np.interp(z, ZE, XE) - x, x - np.interp(z, ZE, XU))
        neck = nf * (1 - w) + (1.412 - z) * w
        c = np.full(len(r), 1.0)
        for s in "LR":
            A, Bp = J["farm." + s], J["hand." + s]
            d = Bp - A
            c = np.where(lab == fig.names.index("farm." + s), 0.67 - (r - A) @ d / (d @ d), c)
        return [np.where(arms(lab, fig), 1.0, hem), neck, c * 0.2]

    def ease(r, lab, fig):
        e = np.full(len(r), 0.010)
        e[np.isin(lab, [fig.names.index(k) for k in ("uarm.L", "uarm.R")])] = 0.013
        for s in "LR":
            A, Bp = J["farm." + s], J["hand." + s]
            d = Bp - A
            t = np.clip((r - A) @ d / (d @ d), 0, 1)
            e = np.where(lab == fig.names.index("farm." + s), 0.013 - 0.002 * t, e)
        return e
    pin = lambda r, lab, fig: ((r[:, 2] < 1.02) | ((r[:, 2] > 1.355) & (np.abs(r[:, 0]) < 0.10))).astype(float) * np.isin(lab, [fig.names.index(k) for k in ("chest", "waist", "pelvis")])
    G = fitted(fig, "cholo", fields, ease, pinf=pin, sim=dict(mass=0.32, bend=0.9, tension=14, shrink=-0.030, selfc=False))
    ps = cut_parts(G, "cholo", (0.25, 0.25), ["velvet_red"])
    edge = lambda r: np.interp(r[:, 2], ZE, XE) - r[:, 0]
    fade = lambda r: smoothstep(-0.005, 0.045, -r[:, 1]) * smoothstep(0.088, 0.035, edge(r))
    F = flap(G, lambda r: np.minimum(np.minimum(edge(r), 0.090 - edge(r)), 0.014 - r[:, 1]), 0.0052, fade=fade)
    fl = mesh_obj("flap", F["v"], F["faces"], uv=np.c_[F["rest"][:, 0], F["rest"][:, 2]] / 0.25)
    # the edge carries a woven gold band
    e0 = edge(F["rest"])
    band = np.array([e0[list(f)].mean() < 0.0135 and F["rest"][list(f), 1].mean() < 0.0 for f in F["faces"]]).astype(int)
    set_mats(fl, ["velvet_red", "zari"], band)
    scale_uv(fl, [(1, 1), (0.28, 0.28)])
    rim(fl, 0.0034)
    front = lambda q: lambda r: (np.abs(edge(r) - q) < 0.004) & (r[:, 1] < 0.0) & (r[:, 2] > 0.985)
    run = edge_path(F, front(0.0))
    F2 = flap(G, lambda r: np.minimum(edge(r) - 0.013, 0.014 - r[:, 1]), 0.0056, fade=fade)
    run2 = edge_path(F2, front(0.013))
    under = edge_path(G, lambda r: (np.abs(r[:, 0] - np.interp(r[:, 2], ZE, XU)) < 0.004) & (r[:, 1] < -0.02) & (r[:, 2] > 1.325))
    cuffs = edge_path(G, lambda r: (np.abs(r[:, 0]) > 0.21) & (r[:, 2] < 1.10))
    trim = [piping("tr", run + under + cuffs, 0.0021, "gold_piping"), piping("tr2", run2, 0.0011, "gold_piping")]
    # a second gold line above each cuff
    for s in "LR":
        A, Bp = J["farm." + s], J["hand." + s]
        d = Bp - A
        t = np.where(G["lab"] == fig.names.index("farm." + s), (G["rest"] - A) @ d / (d @ d), -1)
        cv, cf, ca = clip(G["v"] + vnormals(G["v"], G["faces"]) * 0.0006, G["faces"], 0.615 - np.where(t < 0, 9, t), G["rest"])
        cv, cf, ca = clip(cv, cf, (ca - A) @ d / (d @ d) - 0.48, ca)
        C = dict(v=cv, rest=ca, faces=cf)
        trim.append(piping("tc", edge_path(C, lambda r: (r - A) @ d / (d @ d) > 0.58), 0.0011, "gold_piping"))
    col = collar(G, lambda r: (r[:, 2] > 1.352), lambda p: 0.002 + 0.009 * smoothstep(-0.10, -0.03, p[:, 1]), 0.003, "velvet_red", (0.25, 0.25), "collar", "gold_piping", 0.0018)
    tr = bvh(fl, ps["body"])
    ties = []
    for i, (z, sz) in enumerate(((1.200, 0.030), (1.128, 0.028))):
        x = np.interp(z, ZE, XE)
        h = tr.ray_cast(Vector((x - 0.004, -0.5, z)), Vector((-0.02, 1, 0)))
        n = unit(np.array(h[1]) * np.array([1, 1, 0.3]))
        ties.append(tie_bow(np.array(h[0]) + n * 0.001, n, sz, "patuka_yellow", i + 3))
    b0 = mesh_obj("b0", np.concatenate([co(ps["body"]), co(fl)]), obj_faces(ps["body"]) + [tuple(i + len(ps["body"].data.vertices) for i in f) for f in obj_faces(fl)])
    cholo = part(join("cholo", [weld(join("cholo", [ps["body"], ps["sleeve_L"], ps["sleeve_R"]])), fl, *trim, *col, *ties]), "cholo")

    # ---- skirt
    env = fig.env.hang(1.03, 0.005, 0.085, 0.15)
    sw = 2 * np.pi + 1.05      # the free edge falls over the left thigh

    def fold(Q, T, Z):
        g = smoothstep(1.02, 0.35, Z)
        ph = Q * 21 + 0.9 * noise1(Q * 9, 4)
        w = 0.5 + 0.5 * np.sin(2 * np.pi * ph)
        return (0.003 + 0.020 * g) * w ** 1.2 * (0.55 + 0.45 * noise1(Q * 7 + 2, 6)) + 0.004 * noise2(T * 1.5, Z * 4, 3, 2) + 0.013 * smoothstep(0.90, 1.0, Q) * g
    sk, mi = wrap_tube("gunyu", env, 1.02, 0.165, 0.40 - 1.05, sw, 320, 92, fold, spiral=0.006, border=0.045, hemline=lambda T, Q: 0.018 * smoothstep(0.86, 1.0, Q) - 0.008 * np.cos(T))
    z = co(sk)[:, 2]
    simulate(sk, [fig.col_anim], frames=44, pin=smoothstep(0.93, 0.97, z), mass=0.28, bend=0.7, tension=18, shear=7, selfc=False, dist=0.004)
    col = np.tile(np.arange(319), 91)
    mi = np.where((mi == 0) & (col >= 319 - 7), 2, mi)
    set_mats(sk, ["gunyu_floral", "gunyu_hem", "gunyu_hem"], mi)
    um = np.empty(len(sk.data.loops) * 2, np.float32)
    sk.data.uv_layers[0].data.foreach_get("uv", um)
    um = um.reshape(-1, 2)[:, 0].max()
    scale_uv(sk, [(0.40, 0.40), strip_uv((0.20, 0.06), sk["H"], 0.045), lambda uv: np.c_[uv[:, 1] / 0.20, 1 - np.clip((um - uv[:, 0]) / 0.040, 0.001, 0.999)]])
    rim(sk, 0.0018)
    part(sk, "gunyu")

    # ---- patuka
    es = sash_env(fig, sk, off=0.0165)
    pat = wound("patuka", es, 1.095, 0.945, 4, (0.08, 0.08), ["patuka_yellow"], tilt=0.010, over=0.50, seed=23, fold=0.0056, nf=3.0, gather=1.0, droop=0.006)
    press(cholo, es, 0.98, 1.085)
    part(pat, "patuka")
    end = cloth_end("patuka_end", [sk, pat], 1.092, 0.640, 0.98, 0.036, 0.150, ["patuka_yellow"], (0.08, 0.08), folds=3.6, amp=0.013)
    part(end, "patuka_end")

    # ---- hair with one long braid down the back
    hr = hair(fig, bun=(0.0, 0.93, -0.36), style="none")
    b = hr["bun"]
    clothes = [PARTS[k] for k in ("mannequin", "cholo", "patuka", "gunyu")]
    pts = [b, b + [0.0, 0.030, -0.045], [0.004, 0.105, 1.37], [0.010, 0.120, 1.28], [0.006, 0.125, 1.16], [0.000, 0.135, 1.04], [-0.004, 0.165, 0.93]]
    br, c, nn = braid(fig, pts, clothes, r0=0.0135)
    e = c[-1]
    ts = [tassel(e + np.array([dx, 0.004, 0]), np.array([dx * 2, 0.04, -1.0]), 0.15, 0.010, seed=i) for i, dx in enumerate((-0.013, 0.0, 0.013))]
    part(join("hair", [PARTS.pop("hair"), br, *ts]), "hair")
    jewellery(fig, hr)
    add_face(fig, hr)
    slippers(fig, "leather_red", "gold_piping")
    finish("gunyu-cholo")


def jewellery(fig, hr):
    tr = bvh(*[PARTS[k] for k in ("mannequin", "cholo", "patuka", "patuka_end")])
    rl = Relief(tr, bvh(PARTS["mannequin"]))
    H = hr["H"]
    # yellow and green glass strings
    ys, gs, low = [], [], None
    for i in range(12):
        p, n = hang_loop(0.560 + 0.0135 * i, rl, r=0.0032 + 0.0014 * (i % 2), pend=0.5, width=0.064 + 0.0012 * i, n=130, it=1100, back=(0, 0.062, 1.402 + 0.0010 * i))
        ys.append(glass_string(p, 0.0019, "glass_yellow"))
    yel = part(from_parts("pote_yellow", ys), "pote_yellow")
    for i in range(7):
        p, n = hang_loop(0.880 + 0.011 * i, rl, r=0.0062 + 0.0013 * (i % 3), pend=6, width=0.076, n=140, it=1300, back=(0, 0.066, 1.402 + 0.0008 * i))
        gs.append(glass_string(p, 0.0020, "glass_green"))
        k = int(np.argmin(p[:, 2]))
        low = (p[k], n[k])
    part(from_parts("pote_green", gs), "pote_green")
    out = low[1] * np.array([1, 1, 0.1])
    part(from_parts("tilhari", O1.tilhari(0.078), frame_at(low[0] + low[1] * 0.010 + np.array([0, 0, 0.012]), out)), "tilhari")
    # nine gold beads on a red string
    p, n = hang_loop(0.525, rl, r=0.0078, pend=2, width=0.068, n=150, it=1000)
    k = int(np.argmin(p[:, 2]))
    p, n = np.roll(p, -k, 0), np.roll(n, -k, 0)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1))]
    pp, nnn = np.vstack([p, p[:1]]), np.vstack([n, n[:1]])
    ps = []
    for j in range(-4, 5):
        d = (j * 0.0235) % s[-1]
        c = np.array([np.interp(d, s, pp[:, a]) for a in range(3)])
        c2 = np.array([np.interp((d + 0.004) % s[-1], s, pp[:, a]) for a in range(3)])
        no = np.array([np.interp(d, s, nnn[:, a]) for a in range(3)])
        M = limb_matrix(c, c2 - c, no)
        for q in O1.naugedi_bead(0.0068, 0.0165):
            v = np.asarray(q["verts"])
            ps.append(dict(q, verts=v @ M[:3, :3].T + M[:3, 3]))
    x = O1.pote_strand(pp, 0.0021, "thread_red")
    ps += x if isinstance(x, list) else [x]
    part(from_parts("naugedi", ps), "naugedi")
    # kantha: gold plates close to the neck
    p, n = hang_loop(0.435, rl, r=0.0055, pend=1, width=0.060, n=120, it=900)
    k = int(np.argmin(p[:, 2]))
    p, n = np.roll(p, 60 - k, 0), np.roll(n, 60 - k, 0)
    ps = []
    a = O1.sweep(np.vstack([p, p[:1]]), 0.0034, closed=False, sides=8, mat="thread_red")
    ps += a if isinstance(a, list) else [a]
    for j in range(-5, 6):
        i = 60 + j * 6
        up = np.cross(n[i], p[i + 1] - p[i - 1])
        up = up if up[2] > 0 else -up
        M = frame_at(p[i] + n[i] * 0.0030 + up / np.linalg.norm(up) * 0.004, n[i], up, 0.62 if j else 0.85)
        for q in O1.kantha_plate(0.026):
            v = np.asarray(q["verts"])
            ps.append(dict(q, verts=v @ M[:3, :3].T + M[:3, 3]))
    part(from_parts("kantha", ps), "kantha")
    # head
    ph = np.radians(np.linspace(-104, 104, 60))
    el = np.interp(np.degrees(np.abs(ph)), [0, 35, 70, 104], [36, 31, 18, 6])
    D = np.c_[np.sin(ph), -np.cos(ph), np.tan(np.radians(el))]
    P = np.array([hr["hit"](d, 0.0055) for d in D])
    N = D / np.linalg.norm(D, axis=1, keepdims=True) @ H[:3, :3].T
    a = np.radians(np.linspace(40, 98, 40))
    D2 = np.c_[np.zeros(40), -np.cos(a), np.sin(a)]
    P2 = np.array([hr["hit"](d, 0.0065) for d in D2])
    part(from_parts("sirbandi", O2.sirbandi2(P, N) + O2.parting_chain(P2, D2 @ H[:3, :3].T)), "sirbandi")
    es = [from_parts("m" + s, O2.madwari(0.026), frame_at(ear(fig, s, hr) + np.array([0.004 if s == "L" else -0.004, -0.003, 0.004]), (0.75 if s == "L" else -0.75, -1, 0))) for s in "LR"]
    part(join("madwari", es), "madwari")
    f = fig.final
    noz = (H @ np.array([0.0135, -0.156, 1.4865, 1.0]))[:3]
    h = fig.tree.find_nearest(Vector(noz))
    part(from_parts("phuli", O1.phuli(0.0042), frame_at(np.array(h[0]), np.array(h[1]))), "phuli")
    c = hr["hit"]((0.86, 0.10, 0.36), 0.010)
    part(from_parts("hair_flowers", O2.hair_flowers(), frame_at(c, c - hr["center"], scale=0.95)), "hair_flowers")
    bs = []
    for s in "LR":
        r, M = ring_on_limb(fig, "farm." + s, "hand." + s, 0.915, gap=0.0022)
        bs.append(from_parts("b" + s, O1.chura(r, 9), M))
    part(join("chura", bs), "chura")
    tika(fig, hr)


if __name__ == "__main__":
    main()
