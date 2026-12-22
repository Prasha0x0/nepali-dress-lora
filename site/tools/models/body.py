"""Mannequin: poses the CC0 female base mesh of the Blender Studio 'Human Base Meshes' bundle.

The face sets of the base mesh are the body segments. A one-hot mask of each segment,
smoothed over the mesh graph, gives the skin weights. No armature is necessary.
"""
import hashlib
from common import *

# segment -> face set ids (left side = +X). Right side ids are found by mirroring.
FS_L = dict(uarm=[21], farm=[12], hand=[9], thigh=[24], shin=[15], foot=[14, 25] + [46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63],
            th1=[80], th2=[81], th3=[82, 83], in1=[76], in2=[77], in3=[78, 79], mi1=[72], mi2=[73], mi3=[74, 75],
            ri1=[68], ri2=[69], ri3=[70, 71], pi1=[64], pi2=[65], pi3=[66, 67])
FS_R = dict(uarm=[20], farm=[11], hand=[10], thigh=[23], shin=[16], foot=[13, 26] + list(range(27, 46)),
            th1=[84], th2=[85], th3=[86, 87], in1=[88], in2=[89], in3=[90, 91], mi1=[92], mi2=[93], mi3=[94, 95],
            ri1=[96], ri2=[97], ri3=[98, 99], pi1=[100], pi2=[101], pi3=[102, 103])
FS_C = dict(pelvis=[18], waist=[19], chest=[1], head=[17, 2, 3, 4, 5, 7, 8, 22])
PARENT = dict(waist="pelvis", chest="waist", head="chest", uarm="chest", farm="uarm", hand="farm", thigh="pelvis", shin="thigh", foot="shin",
              th1="hand", th2="th1", th3="th2", in1="hand", in2="in1", in3="in2", mi1="hand", mi2="mi1", mi3="mi2",
              ri1="hand", ri2="ri1", ri3="ri2", pi1="hand", pi2="pi1", pi3="pi2")


def rot(axis, deg):
    return np.array(Matrix.Rotation(math.radians(deg), 3, Vector(axis)))


def smoothmask(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(x):
    return x / max(np.linalg.norm(x), 1e-12)


def about(axis, ang):
    return np.array(Matrix.Rotation(float(ang), 3, Vector(unit(axis))))


def align(a, b):
    """Smallest rotation from direction a to direction b."""
    a, b = unit(np.asarray(a, float)), unit(np.asarray(b, float))
    c = np.cross(a, b)
    if np.linalg.norm(c) < 1e-9:
        return np.eye(3)
    return about(c, math.atan2(np.linalg.norm(c), a @ b))


def local_rotations(J, pose):
    """Rotation of each bone in the frame of its parent.
    pose values: (rx, ry, rz) in degrees, or dict(dir=world direction of the bone, palm=world direction that the palm looks to).
    'curl.L': degrees for (index, middle, ring, little, thumb)."""
    L, Gl = {}, {}
    for s in ("L", "R"):
        w = J["hand." + s]
        a, b = J["in1." + s] - w, J["pi1." + s] - w
        n = unit(np.cross(a, b))
        d = J["mi3." + s] - J["mi1." + s]
        if d @ n < unit(J["mi1." + s] - w) @ n * np.linalg.norm(d):
            n = -n
        J["palm." + s] = n
    child = dict(uarm="farm", farm="hand", hand="mi1")

    def glob(k):
        if k in Gl:
            return Gl[k]
        base, side = (k.split(".") + [""])[:2]
        par = PARENT.get(base)
        P = np.eye(3) if par is None else glob(par if par in FS_C else par + "." + side)
        p = pose.get(k, (0, 0, 0))
        if isinstance(p, dict):
            d0 = unit(J[child[base] + "." + side] - J[k])
            t = unit(np.array(p["dir"], float))
            Rw = align(P @ d0, t) @ P
            if "palm" in p:
                pn = Rw @ J["palm." + side]
                pn = pn - t * (pn @ t)
                q = np.array(p["palm"], float)
                q = q - t * (q @ t)
                ang = math.atan2(np.cross(pn, q) @ t, pn @ q)
                Rw = about(t, ang * p.get("share", 1.0)) @ Rw
            R = P.T @ Rw
        elif base[:2] in ("th", "in", "mi", "ri", "pi") and base[2:].isdigit():
            i = int(base[2])
            c = pose.get("curl." + side, (0, 0, 0, 0, 0))[["in", "mi", "ri", "pi", "th"].index(base[:2])]
            n = J["palm." + side]
            nxt = J.get(f"{base[:2]}{min(i + 1, 3)}.{side}")
            prv = J[k] if i < 3 else J[f"{base[:2]}2.{side}"]
            d = unit((nxt if i < 3 else J[k]) - prv)
            if base[:2] == "th":
                m = unit(0.75 * unit(J["mi1." + side] - J["th1." + side]) + 0.5 * n)
                R = about(np.cross(d, m), math.radians(c * (1.0, 0.8, 0.8)[i - 1]))
            else:
                R = about(np.cross(d, n), math.radians(c * (0.75, 1.15, 0.8)[i - 1]))
                if i == 1:  # close the gaps between the fingers
                    m = unit(J["mi2." + side] - J["mi1." + side])
                    dd, mm = d - n * (d @ n), m - n * (m @ n)
                    R = R @ about(n, 0.75 * math.atan2(np.cross(dd, mm) @ n, dd @ mm))
        else:
            r = np.array(p, float)
            R = rot((0, 0, 1), r[2]) @ rot((0, 1, 0), r[1]) @ rot((1, 0, 0), r[0])
        L[k] = R
        Gl[k] = P @ R
        return Gl[k]
    for k in list(FS_C) + [b + "." + s for s in "LR" for b in FS_L]:
        glob(k)
    return L


def graph(o):
    import itertools
    n = len(o.data.vertices)
    e = np.empty(len(o.data.edges) * 2, np.int32)
    o.data.edges.foreach_get("vertices", e)
    e = e.reshape(-1, 2)
    deg = np.bincount(e.ravel(), minlength=n).astype(float)
    return e, np.maximum(deg, 1)


def smooth_field(f, e, deg, it, lam=0.5):
    f = f.copy()
    for _ in range(it):
        s = np.zeros_like(f)
        np.add.at(s, e[:, 0], f[e[:, 1]])
        np.add.at(s, e[:, 1], f[e[:, 0]])
        f += lam * (s / deg[:, None] - f)
    return f


def load():
    reset()
    with open(HBM, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != HBM_SHA256:
            raise RuntimeError(f"{HBM} is not the file of the Human Base Meshes bundle 1.4.1")
    with bpy.data.libraries.load(HBM) as (a, b):
        b.objects = [n for n in a.objects if n.startswith("GEO-body_female_realistic")]
    o = [x for x in b.objects if x.name == "GEO-body_female_realistic"][0]
    eyes = {k: [x for x in b.objects if x.name.endswith("eye." + k)][0] for k in "LR"}
    for x in [o, *eyes.values()]:
        link(x)
        x.parent = None
    for k, x in eyes.items():
        x["c"] = [0.0329 if k == "L" else -0.0329, -0.1210, 1.5344]
        x.matrix_world = Matrix.Identity(4)
    o.matrix_world = Matrix.Identity(4)
    return o, eyes


def build(pose, eyelid=-21.0, res=1, frames=2):
    """pose: dict bone -> (rx, ry, rz) in degrees in the body frame, with .L or .R for the limbs.

    Returns (body object, info). info has joints and measurement helpers after the pose.
    """
    o, eyes = load()
    v = co(o)
    fs = np.empty(len(o.data.polygons), np.int32)
    o.data.attributes[".sculpt_face_set"].data.foreach_get("value", fs)
    n = len(v)
    names = list(FS_C) + [k + ".L" for k in FS_L] + [k + ".R" for k in FS_R]
    sets = {**FS_C, **{k + ".L": s for k, s in FS_L.items()}, **{k + ".R": s for k, s in FS_R.items()}}
    W = np.zeros((n, len(names)))
    owner = {}
    for i, k in enumerate(names):
        for s in sets[k]:
            owner[s] = i
    for p in o.data.polygons:
        for vi in p.vertices:
            W[vi, owner[int(fs[p.index])]] += 1
    W /= W.sum(1, keepdims=True)
    hard = W.copy()
    e, deg = graph(o)
    big = smooth_field(W, e, deg, 26)
    small = smooth_field(W, e, deg, 4)
    fing = np.array([names.index(k) for k in names if k[:2] in ("th", "in", "mi", "ri", "pi") and k[2].isdigit() or k[:4] == "hand"])
    m = hard[:, fing].sum(1)
    m = smooth_field(m[:, None], e, deg, 3)
    W = big * (1 - m) + small * m
    W /= W.sum(1, keepdims=True)

    # joints: centre of the ring that two segments share
    def ring(a, b):
        ia, ib = names.index(a), names.index(b)
        k = (hard[:, ia] > 0) & (hard[:, ib] > 0)
        c = v[k]
        return (c.min(0) + c.max(0)) / 2 if len(c) else None
    J = {}
    for k in names:
        base, side = (k.split(".") + [""])[:2]
        if base == "pelvis":
            J[k] = np.array([0, 0.01, 0.90])
            continue
        par = PARENT[base]
        par = par if par in FS_C else par + "." + side
        J[k] = ring(k, par)
    for s, sg in (("L", 1), ("R", -1)):
        J["uarm." + s] = np.array([0.158 * sg, 0.022, 1.325])
        J["thigh." + s] = np.array([0.088 * sg, 0.0, 0.855])
    J["head"] = np.array([0, -0.015, 1.405])
    J["chest"] = np.array([0, 0.01, 1.06])

    # calm eyes: turn the upper lids down over the eyeball
    for s, eo in eyes.items():
        c = np.array(eo["c"])
        ev = co(eo) + c
        R = np.linalg.norm(co(eo), axis=1).max()
        d = v - c
        r = np.linalg.norm(d, axis=1)
        el = np.degrees(np.arctan2(d[:, 2], -d[:, 1]))
        near = (r < 0.030) & (d[:, 1] < 0.004)
        w = np.clip(1 - (np.abs(d[:, 0]) / 0.0185) ** 4, 0, 1) * np.clip((0.030 - r) / 0.010, 0, 1)
        e0, e1 = 14.0, 62.0
        new = np.where(el > e1, el, np.where(el > e0, eyelid + (el - e0) * (e1 - eyelid) / (e1 - e0), np.where(el > 0, el + (eyelid - e0) * np.clip(el / e0, 0, 1), el)))
        da = np.radians((new - el) * w) * near
        rr = np.hypot(d[:, 1], d[:, 2])
        a = np.radians(el) + da
        mv = near & (np.abs(da) > 1e-5)
        v[mv, 1] = c[1] - rr[mv] * np.cos(a[mv])
        v[mv, 2] = c[2] + rr[mv] * np.sin(a[mv])
        d = v - c
        r = np.linalg.norm(d, axis=1)
        push = mv & (r < R + 0.0011) & (d[:, 1] < -0.002)
        v[push] = c + d[push] / r[push][:, None] * (R + 0.0011)

    # a calm carved face: closed mouth, softer brow and jaw, a trace of a smile
    x, y, z = v.T
    lip = np.clip(1 - (np.abs(x) / 0.030) ** 4, 0, 1) * (y < -0.128)
    zl = 1.4672 + 2.2 * x ** 2
    up_, lo_ = np.clip(1 - (z - zl) / 0.010, 0, 1) * (z >= zl), np.clip(1 - (zl - z) / 0.010, 0, 1) * (z < zl)
    v[:, 2] += lip * (-0.0015 * up_ + 0.0015 * lo_)
    v[:, 2] += 0.0016 * np.exp(-((np.abs(x) - 0.024) / 0.008) ** 2 - ((z - 1.468) / 0.010) ** 2) * (y < -0.11)
    face = smoothmask(1.405, 1.43, v[:, 2]) * (1 - smoothmask(1.585, 1.61, v[:, 2])) * smoothmask(0.055, 0.085, -v[:, 1])
    ears = np.exp(-((np.abs(v[:, 0]) - 0.078) / 0.012) ** 2)
    keep = np.maximum(np.exp(-(v[:, 0] / 0.027) ** 4 - ((v[:, 2] - 1.468) / 0.016) ** 4), 0.75 * np.exp(-(v[:, 0] / 0.020) ** 4 - ((v[:, 2] - 1.502) / 0.022) ** 4))
    for c in ((0.0329, 1.5344), (-0.0329, 1.5344)):
        keep = np.maximum(keep, np.exp(-(((v[:, 0] - c[0]) / 0.021) ** 2 + ((v[:, 2] - c[1]) / 0.013) ** 2) ** 2))
    fm = smooth_field((face * (1 - ears) * (1 - keep))[:, None], e, deg, 4)
    sm = smooth_field(v, e, deg, 14)
    v = v * (1 - fm) + (sm + 0.25 * (v - sm)) * fm
    jaw = (1 - smoothmask(1.445, 1.515, v[:, 2])) * smoothmask(1.395, 1.425, v[:, 2]) * smoothmask(0.005, 0.05, -v[:, 1])
    v[:, 0] *= 1 - 0.10 * jaw
    mouth = np.exp(-(v[:, 0] / 0.034) ** 4 - ((v[:, 2] - 1.467) / 0.018) ** 4) * (v[:, 1] < -0.11)
    v[:, 0] *= 1 - 0.13 * mouth
    nk = smoothmask(1.365, 1.395, v[:, 2]) * (1 - smoothmask(1.415, 1.45, v[:, 2])) * (np.abs(v[:, 0]) < 0.075)
    v[:, 0] *= 1 - 0.07 * nk
    n0 = np.exp(-((np.abs(v[:, 0]) - 0.013) / 0.007) ** 2 - ((v[:, 2] - 1.496) / 0.012) ** 2) * (v[:, 1] < -0.13)
    v[:, 0] *= 1 - 0.10 * n0

    # a display figure: smooth the torso into one calm volume
    ch = hard[:, [names.index("chest"), names.index("waist"), names.index("pelvis"), names.index("thigh.L"), names.index("thigh.R")]].sum(1)
    ch *= np.clip((1.345 - v[:, 2]) / 0.05, 0, 1)
    ch = smooth_field(ch[:, None], e, deg, 6)
    sm = smooth_field(v, e, deg, 24)
    v = v * (1 - ch) + (sm + 0.45 * (v - sm)) * ch

    # forward kinematics
    order = ["pelvis", "waist", "chest", "head"] + [b + "." + s for s in "LR" for b in FS_L]
    idx = [names.index(x) for x in ("uarm.L", "uarm.R", "thigh.L", "thigh.R")]
    k = smooth_field((W[:, idx] * 4 * (1 - W[:, idx])).max(1)[:, None], e, deg, 4)

    LR = local_rotations(J, pose)

    def solve(frac):
        """frac 0 = arms in the pose of the base mesh, 1 = final pose. Legs, torso and head are always final."""
        G = {}

        def glob(kk):
            if kk in G:
                return G[kk]
            base, side = (kk.split(".") + [""])[:2]
            R = LR[kk]
            if base in FS_L and base not in ("thigh", "shin", "foot") and frac < 1:
                a = Matrix(R).to_quaternion()
                R = np.array(Matrix.Rotation(a.angle * frac, 3, a.axis)) if a.angle > 1e-6 else np.eye(3)
            j = J[kk]
            L = np.eye(4)
            L[:3, :3] = R
            L[:3, 3] = j - R @ j
            if base == "pelvis":
                L[:3, 3] += np.array(pose.get("shift", (0, 0, 0)))
                G[kk] = L
            else:
                par = PARENT[base]
                par = par if par in FS_C else par + "." + side
                G[kk] = glob(par) @ L
            return G[kk]
        M = np.stack([glob(kk) for kk in names])
        T = np.einsum("nb,bij->nij", W, M)
        v2 = np.einsum("nij,nj->ni", T, np.c_[v, np.ones(n)])[:, :3]
        v2 = v2 * (1 - k * 0.7) + smooth_field(v2, e, deg, 8) * k * 0.7
        return v2, M
    v2, M = solve(1.0)
    zmin = v2[:, 2].min()
    o.modifiers.clear()
    o.name = o.data.name = "mannequin"
    s = o.modifiers.new("s", "SUBSURF")
    s.levels = s.render_levels = res
    fine = []
    for fr in np.linspace(0, 1, frames):
        vv, _ = solve(fr)
        vv[:, 2] -= zmin
        set_co(o, vv)
        bpy.context.view_layer.update()
        fine.append(co(o, True))
    apply_mods(o)
    H = M[names.index("head")]
    for s, eo in eyes.items():
        ev = co(eo) + np.array(eo["c"])
        ev = (np.c_[ev, np.ones(len(ev))] @ H.T)[:, :3]
        ev[:, 2] -= zmin
        set_co(eo, ev)
    JP = {}
    for i, kk in enumerate(names):
        p = (M[i] @ np.r_[J[kk], 1])[:3]
        p[2] -= zmin
        JP[kk] = p
    M = M.copy()
    M[:, 2, 3] -= zmin
    info = dict(joints=JP, mats={kk: M[i] for i, kk in enumerate(names)}, rest=J, names=names, fine=fine, nfine=len(fine[0]))
    # segment label per (subdivided) vertex, used to select torso and arms
    activate(o)
    for x in eyes.values():
        x.select_set(True)
    nb = len(o.data.vertices)
    bpy.ops.object.join()
    fs2 = np.empty(len(o.data.polygons), np.int32)
    o.data.attributes[".sculpt_face_set"].data.foreach_get("value", fs2)
    lab = np.zeros(len(o.data.vertices), int)
    for p in o.data.polygons:
        s = int(fs2[p.index]) if p.vertices[0] < nb else 17
        for vi in p.vertices:
            lab[vi] = owner.get(s, names.index("head"))
    info["label"] = lab
    info["faces"] = [tuple(p.vertices) for p in o.data.polygons if p.vertices[0] < nb]
    o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
    o.data.materials.clear()
    return o, info


POSES = {
    "haku-patasi": {"thigh.L": (0, 2.6, 0), "thigh.R": (0, -2.6, 0), "chest": (-1, 0, 0), "head": (5, 0, 4),
                    "uarm.L": (4, 9, 0), "uarm.R": (4, -9, 0), "farm.L": (-28, 8, 0), "farm.R": (-28, -8, 0)},
}

if __name__ == "__main__":
    a = args()
    o, info = build(POSES[a[0]] if a else {})
    for k in ("uarm.L", "farm.L", "hand.L", "head", "thigh.L", "shin.L", "foot.L"):
        print("J", k, info["joints"][k].round(3))
    o.data.materials.append(simple_mat("clay", (0.42, 0.22, 0.14), 0.62))
    turn([dict(az=0), dict(az=60), dict(az=0, target=(0, -.05, 1.5), dist=1.1), dict(az=50, target=(0, -.05, 1.5), dist=1.1)], os.path.join(WORK, "body1.jpg"), res=(480, 720), samples=24)
