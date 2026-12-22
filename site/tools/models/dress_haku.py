"""Haku Patasi: the black sari with the crimson border of the Newar (Jyapu) women of the Kathmandu Valley."""
from garments import *

# the right hand rests on the waist cloth, the left arm hangs
POSE = stand(head=(6, 0, -5), **{"uarm.R": dict(dir=(-0.34, 0.12, -1)), "farm.R": dict(dir=(0.40, -0.92, -0.20), palm=(0.1, 1, 0.1), share=0.5),
                                 "hand.R": dict(dir=(0.93, -0.07, -0.34), palm=(0, 1, 0.0)), "curl.R": (19, 20, 22, 25, 10)})


def main():
    fig = Fig(POSE)
    J = fig.J
    # ---- blouse
    V = (0.018, 1.215)  # bottom of the neck opening (x, z)

    def fields(r, lab, fig):
        x, y, z = r.T
        hem = z - 0.99
        front = y < 0.0
        neck_f = np.hypot((x - V[0] * 0) / 0.078, np.where(z < 1.36, (z - 1.36) / 0.135, (z - 1.36) / 0.4)) - 1
        neck_b = (1.395 - z) / 0.05
        neck = np.where(front, np.minimum(neck_f, (1.44 - z) / 0.05 + 0.4), neck_b)
        w = smoothstep(-0.02, 0.03, y)
        neck = np.minimum(neck_f + 3 * w, neck_b + 3 * (1 - w)) * 0.05
        c = np.full(len(r), 1.0)
        for s in "LR":
            k = np.isin(lab, [fig.names.index("farm." + s)])
            A, Bp = fig.info["rest"]["farm." + s], fig.info["rest"]["hand." + s]
            d = Bp - A
            t = (r - A) @ d / (d @ d)
            c = np.where(k, 0.88 - t, c)
        return [np.where(arms(lab, fig), 1.0, hem), neck, c * 0.2]

    def ease(r, lab, fig):
        e = np.full(len(r), 0.009)
        e[np.isin(lab, [fig.names.index(k) for k in ("uarm.L", "uarm.R")])] = 0.012
        e[np.isin(lab, [fig.names.index(k) for k in ("farm.L", "farm.R")])] = 0.010
        return e
    pin = lambda r, lab, fig: ((r[:, 2] < 1.03) | ((r[:, 2] > 1.36) & (np.abs(r[:, 0]) < 0.10))).astype(float) * np.isin(lab, [fig.names.index(k) for k in ("chest", "waist", "pelvis")])
    G = fitted(fig, "blouse", fields, ease, pinf=pin, sim=dict(mass=0.2, bend=0.35, tension=12, shrink=-0.025, selfc=False))
    ps = cut_parts(G, "blouse", (0.16, 0.16), ["haku_blouse"])
    neck = edge_path(G, lambda r: r[:, 2] > 1.1)
    cuffs = edge_path(G, lambda r: (np.abs(r[:, 0]) > 0.21) & (r[:, 2] < 1.05))
    trim = piping("bl_trim", neck + cuffs, 0.0021, "red_piping")
    bl_body = mesh_obj("bl_body", co(ps["body"]), obj_faces(ps["body"]))
    base = weld(join("blouse", [ps["body"], ps["sleeve_L"], ps["sleeve_R"]]))
    rim(base, 0.0020)
    blouse = part(join("blouse", [base, trim]), "blouse")

    # ---- the patasi: ONE cloth. It starts at the right front, makes the front pleats, goes around the left side, the back
    # and the right side, and then its red edge climbs across the legs and is tucked in at the left hip.
    env = fig.env.hang(1.03, 0.005, 0.040, 0.2)
    A0, SW = -0.95, 2 * np.pi + 2.05
    K, W0, W1 = 12, -0.80, 0.75           # pleats between these angles of the first turn

    def hem(th):
        low = 0.262 - 0.010 * np.cos(th)
        x = (th - (2 * np.pi - 1.18)) / 2.12
        y = np.clip(x, 0, 1)
        return low + 0.72 * (0.30 * y ** 2 * (3 - 2 * y) + 0.70 * y ** 1.25) * (x > 0)
    sx = np.array([0, .10, .28, .50, .62, .76, .90, 1.0])
    ns = np.array([0, .40, .85, 1.0, .72, .36, .10, 0.0])
    xs = np.array([0, .20, .66, 1.20, 1.16, .74, .80, 1.0])

    def fold(Q, T, Z):
        first = smoothstep(W0 - 0.10, W0 + 0.05, T) * (1 - smoothstep(W1 - 0.02, W1 + 0.25, T))
        k = (T - W0) / (W1 - W0) * K + 0.45 * noise1(T * 4, 3)
        i = np.floor(k)
        p = k - i
        a = (0.0040 + 0.0135 * smoothstep(1.0, 0.35, Z)) * (1 + 0.60 * noise1(i * 0.77 + 3, 4) + 0.55 * np.isin(i, (2, 6, 9)) * smoothstep(0.75, 0.30, Z)) * first
        out = np.interp(p, sx, ns) * a
        tang = (np.interp(p, sx, xs) - p) * (W1 - W0) / K * 0.20 * 0.72 * first * smoothstep(1.02, 0.75, Z)
        # soft hanging folds elsewhere
        g = smoothstep(0.98, 0.35, Z) * (1 - first)
        w = T / (2 * np.pi) * 13 + 0.8 * noise1(T * 1.7, 12) + 0.5 * (1 - Z)
        soft = (0.5 + 0.5 * np.sin(2 * np.pi * w)) ** 1.4 * 0.0085 * (0.55 + 0.45 * noise1(T * 2.3 + 4, 8))
        # pull lines that run up to the tuck at the left hip
        e = smoothstep(2 * np.pi - 1.5, 2 * np.pi - 0.6, T)
        u = np.arctan2(1.02 - Z, 0.20 * np.maximum(2 * np.pi + 1.10 - T, 0.02))
        pull = 0.0058 * (0.5 + 0.5 * np.sin(u * 17 + 0.8 * noise1(u * 3, 5))) * e * smoothstep(0.02, 0.14, 1.02 - Z)
        lift = (0.0050 + 0.0165 * smoothstep(1.0, 0.35, Z)) * smoothstep(2 * np.pi - 1.55, 2 * np.pi - 0.85, T)
        # one shallow hanging fold in the outer panel, below the right hip
        hang = 0.0125 * np.exp(-((T - (2 * np.pi - 0.78) + 0.35 * (1 - Z)) / 0.13) ** 2) + 0.0085 * np.exp(-((T - (2 * np.pi - 1.18) + 0.25 * (1 - Z)) / 0.11) ** 2)
        hang = hang * smoothstep(0.92, 0.50, Z)
        return out + soft * g * (1 - e) + pull + lift + hang, tang
    sk = one_cloth("patasi", env, 1.02, hem, A0, SW, 620, 74, 0.098, fold, spiral=0.010)
    ej = sash_env(fig, None, off=0.0175)
    kk = Envelope(co(sk), sig=1.0)
    ej.R = gauss(np.maximum(ej.R, (kk.R + 0.0035) * (1 - smoothstep(0.955, 0.990, ej.z)[:, None])), 1.2, 0, False)
    press(sk, ej, 0.955, 1.03, gap=0.0035)
    rim(sk, 0.0022)
    part(sk, "patasi")

    # ---- white waist cloth: flat, thin, its folds run to the left hip
    jani = wound("jani", ej, 1.108, 0.952, 3, (0.08, 0.08), ["white_cotton"], tilt=0.006, over=0.34, seed=11, fold=0.0066, nf=2.4, puff=0.0045, layer=0.0032, gather=1.10, droop=0.013)
    press(blouse, ej, 0.99, 1.10, gap=0.0045)
    press(bl_body, ej, 0.99, 1.10, gap=0.0045)
    end = cloth_end("je", [sk, jani], 1.100, 0.790, 0.98, 0.036, 0.120, ["white_cotton", "ga_border"], (0.08, 0.08), border=0.030, folds=2.6)
    part(join("jani", [jani, end]), "jani")

    # ---- shawl (ga): from the right waist across the chest, over the left shoulder, down the back
    ga(fig, bl_body, sk, jani)
    bpy.data.objects.remove(bl_body)

    hr = hair(fig)
    jewellery(fig, hr)
    add_face(fig, hr)
    slippers(fig, "leather_red", "gold_piping")
    finish("haku-patasi")


def ga(fig, blouse, up, jani):
    """The shawl: from the back around the right side of the waist, across the chest, over the left shoulder and down the back."""
    tr = bvh(fig.torso, blouse, up, jani)
    C = np.array([[0.02, 0.135, 1.050], [-0.070, 0.125, 1.050], [-0.140, 0.065, 1.058], [-0.158, -0.020, 1.075], [-0.118, -0.105, 1.125], [-0.050, -0.150, 1.185], [0.025, -0.150, 1.250],
                  [0.092, -0.108, 1.318], [0.130, -0.045, 1.366], [0.139, 0.025, 1.376], [0.133, 0.085, 1.328], [0.122, 0.120, 1.240], [0.112, 0.135, 1.12], [0.098, 0.150, 0.98], [0.095, 0.165, 0.84], [0.093, 0.175, 0.735]])
    nv, nu = 230, 76
    c = catmull(C, nv)
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    o = c.copy()
    o[:, 2] = 0
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    s /= s[-1]
    top = s[int(np.argmax(c[:, 2]))]
    up_w = np.exp(-((s - top) / 0.075) ** 2)[:, None]
    n = o / np.linalg.norm(o, axis=1, keepdims=True) * (1 - up_w) + np.array([0.30, 0, 1.0]) * up_w
    n -= t * (n * t).sum(1, keepdims=True)
    n = gauss(n / np.linalg.norm(n, axis=1, keepdims=True), 5, 0, False)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    b = np.cross(n, t)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    q = np.linspace(-0.5, 0.5, nu)
    at = lambda v: np.interp(s, [0, 0.22, 0.36, top - 0.06, top, top + 0.08, 0.80, 1], v)
    W = gauss(at([0.12, 0.14, 0.215, 0.190, 0.136, 0.140, 0.190, 0.225]), 6, 0, False)
    P = np.zeros((nv, nu, 3))
    for i in range(nv):
        base = c[i] + b[i] * (q * W[i])[:, None]
        for j in range(nu):
            h = tr.ray_cast(Vector(base[j] + n[i] * 0.16), Vector(-n[i]), 0.32)
            P[i, j] = np.array(h[0]) if h[0] is not None else base[j] - n[i] * 0.02
    P = gauss(gauss(P, 2.0, 0, False), 2.0, 1, False)
    P = taut(P, n, 260)
    P = gauss(gauss(P, 3.0, 0, False), 1.5, 1, False)
    # folds: they run along the cloth, are deep on the shoulder and open to the chest and to the free end
    amp = gauss(at([0.004, 0.005, 0.0065, 0.0085, 0.0070, 0.0080, 0.0110, 0.0140]), 6, 0, False)
    Q, S = np.meshgrid(q, s)
    ph = (Q + 0.5) * 7.2 + 0.75 * noise2(Q * 2.4 + 5, S * 4, 9, 2) + 0.55 * (S - top)
    f = np.abs(np.sin(np.pi * ph)) ** 0.85
    f2 = np.abs(np.sin(np.pi * (ph * 2.3 + 0.6 * noise2(Q * 4, S * 7, 14, 2)))) ** 0.9
    edge = smoothstep(0.5, 0.43, np.abs(Q))
    big = 0.006 * noise2(Q * 1.5, S * 6, 31, 2) * smoothstep(top + 0.1, 1, S)
    off = 0.0068 + amp[:, None] * (f * 0.78 + f2 * 0.22) * (0.25 + 0.75 * edge) + big + 0.006 * smoothstep(top + 0.1, 1, S)
    off[0:12] *= np.linspace(0.3, 1, 12)[:, None]
    P += n[:, None] * off[..., None]
    P = gauss(P, 0.7, 1, False)
    U = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[95], axis=0), axis=1))]
    V = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    g = grid_obj("ga", P, U, -V[:, None])
    fn = vnormals(P.reshape(-1, 3), grid_faces(nu, nv))
    if (fn.reshape(nv, nu, 3)[60:150] * n[60:150, None]).sum() < 0:
        g.data.flip_normals()
    col = np.tile(np.arange(nu - 1), nv - 1)
    row = np.repeat(np.arange(nv - 1), nu - 1)
    L, bw = V[-1], 7
    er = int(np.searchsorted(V, L - 0.062))
    m = np.where((col < bw) | (col >= nu - 1 - bw), 1, 0)
    m = np.where(row >= er, 2, m)
    set_mats(g, ["white_cotton", "ga_border", "ga_border"], m)
    We, wb, le = U[-1], U[bw], V[-1] - V[er]

    def edge_uv(uv):
        d = np.minimum(uv[:, 0], We - uv[:, 0]) / wb
        return np.c_[uv[:, 1] / 0.16, 1 - np.clip(d, 0, 1) * 0.92]
    scale_uv(g, [(0.08, 0.08), edge_uv, lambda uv: np.c_[uv[:, 0] / 0.16, 1 - np.clip((L + uv[:, 1]) / le, 0, 1) * 0.92]])
    rim(g, 0.0020)
    e = P[-1]
    k = np.linspace(0, nu - 1, 84)
    E = np.c_[[np.interp(k, np.arange(nu), e[:, a]) for a in range(3)]].T
    fr = fringe("fr", E, (0, 0.06, -1), 0.030, ["thread_red"])
    part(join("ga", [g, fr]), "ga")


def jewellery(fig, hr):
    tr = bvh(*[PARTS[k] for k in ("mannequin", "blouse", "jani", "ga", "patasi")])
    rl = Relief(tr, bvh(PARTS["mannequin"]))
    p, n = hang_loop(0.92, rl, r=0.0065, pend=7, width=0.075)
    pat = [("barrel", 0.0056, 0.0105, "coral")] * 5 + [("round", 0.0040, 0.0050, "gold")]
    i = int(np.argmin(p[:, 2]))
    beads = from_parts("coral_string", O1.bead_strand(np.roll(p, -i, 0), np.roll(n, -i, 0), pat, True))
    out = unit(n[i] * np.array([0.4, 1, 0.1])) + np.array([0, -0.5, 0.05])
    ty = from_parts("ty", O2.tayo2(0.088, 0.088), frame_at(p[i] + n[i] * 0.004 + np.array([0, 0, -0.004]), out))
    part(join("tayo", [ty]), "tayo")
    part(beads, "coral_string")
    p2, n2 = hang_loop(0.56, rl, r=0.004, pend=0.5, width=0.07)
    part(from_parts("sikha", O1.sikha_chain(np.vstack([p2, p2[:1]]), np.vstack([n2, n2[:1]]), 0.0045)), "sikha")
    # hair: lunswan at the side of the bun, flowers, chain
    d = np.array([-0.80, 0.42, 0.42])
    # it lies flat on the hair: normal of the surface, and lifted until the whole rim is free
    e1 = np.cross(d, [0, 0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    e2 /= np.linalg.norm(e2)
    th, C = bvh(PARTS["hair"]), hr["center"]

    def top(q):
        h = th.ray_cast(Vector(C + q / np.linalg.norm(q) * 0.30), Vector(-q))[0]
        return np.array(h)
    near = np.array([top(d + i * e1 + j * e2) for i in np.linspace(-0.3, 0.3, 21) for j in np.linspace(-0.3, 0.3, 21)])
    c = top(d)
    near = near[np.linalg.norm(near - c, axis=1) < 0.027]
    m = near.mean(0)
    o = np.linalg.svd(near - m)[2][2]
    o *= np.sign(o @ (c - C))
    lift = float((np.percentile((near - m) @ o, 97)) - 0.0005)
    c = m
    print("LUNSWAN lift", round(lift, 4), "points", len(near), "normal", o.round(2))
    part(from_parts("lunswan", O2.lunswan2(0.024), frame_at(c + o * lift, o)), "lunswan")
    bd = hr["bun_dir"]
    c = hr["bun"] + np.array([-0.045, 0.012, 0.028]) + 0.0045 * np.array([-0.85, 0.15, 0.5])
    part(from_parts("flowers", O2.hair_flowers(), frame_at(c, np.array([-0.85, 0.15, 0.5]), scale=0.95)), "hair_flowers")
    es = []
    for s in "LR":
        e = ear(fig, s, hr)
        es.append(from_parts("e" + s, O2.earring_drop(0.040), frame_at(e, (0.35 if s == "L" else -0.35, -1, 0))))
    part(join("earrings", es), "earrings")
    bs = []
    for s in "LR":
        r, M = ring_on_limb(fig, "farm." + s, "hand." + s, 0.90)
        bs.append(from_parts("b" + s, O1.bangle_set(r, 4), M))
    part(join("bangles", bs), "bangles")
    ks = []
    for s in "LR":
        r, M = ring_on_limb(fig, "shin." + s, "foot." + s, 0.90, gap=0.004)
        ks.append(from_parts("k" + s, O1.kalli(r + 0.0045), M))
    part(join("kalli", ks), "kalli")
    tika(fig, hr)


if __name__ == "__main__":
    main()
