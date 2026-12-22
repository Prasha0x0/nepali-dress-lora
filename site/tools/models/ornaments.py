"""Procedural dress ornaments in metres. Requires only NumPy.

Z is up, X is the wearer's left, and the decorated face looks towards -Y.
A hanging ornament has its top attachment at the origin. Wrist and ankle
ornaments are centred on the limb axis. Path coordinates are bead or chain
centre lines. Surface normals control which side carries the decoration.

The designs are stylised reconstructions. Dimensions and stone settings can
be adjusted for a particular garment or collection object.
"""

import numpy as np


_TAU = 2.0 * np.pi
_FRONT = np.array([0., -1., 0.])
_UP = np.array([0., 0., 1.])
_ORIGIN = (0., 0., 0.)


def _unit(a):
    a = np.asarray(a, dtype=np.float64)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(n < 1e-14):
        raise ValueError("A direction has zero length")
    return a / n


def _angles(n):
    if int(n) != n or n < 3:
        raise ValueError("A ring needs at least three vertices")
    return np.arange(int(n)) * (_TAU / n)


def _piece(v, f, mat, name):
    return [dict(name=name, verts=np.asarray(v, dtype=np.float64),
                 faces=f, mat=mat, uv=None)]


def _merge(parts, name):
    groups = {}
    for part in parts:
        for m in part:
            vs, fs, offset = groups.setdefault(m["mat"], [[], [], 0])
            vs.append(m["verts"])
            fs.extend(tuple(i + offset for i in f) for f in m["faces"])
            groups[m["mat"]][2] += len(m["verts"])
    return [dict(name=name + "_" + mat, verts=np.concatenate(vs), faces=fs,
                 mat=mat, uv=None) for mat, (vs, fs, _) in groups.items()]


def _place(mesh, pos=_ORIGIN, basis=None):
    pos = np.asarray(pos)
    return [dict(m, verts=(m["verts"] if basis is None else
                           m["verts"] @ basis.T) + pos) for m in mesh]


def _basis(z, front):
    z = _unit(z)
    front = np.asarray(front, dtype=float)
    f = front - z * np.dot(front, z)
    if np.linalg.norm(f) < 1e-8:
        a = np.eye(3)[np.argmin(np.abs(z))]
        f = a - z * np.dot(a, z)
    y = -_unit(f)
    return np.column_stack((np.cross(y, z), y, z))


def _roty(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def _loft(rings, mat, name, loop=False):
    # Each end is a single pole, or a convex or star-shaped cap.
    verts, ids, faces = [], [], []
    offset = 0
    for ring in rings:
        ring = np.asarray(ring).reshape(-1, 3)
        verts.append(ring)
        ids.append(list(range(offset, offset + len(ring))))
        offset += len(ring)
    for k in range(len(ids) if loop else len(ids) - 1):
        a, b = ids[k], ids[(k + 1) % len(ids)]
        n = max(len(a), len(b))
        for i in range(n):
            j = (i + 1) % n
            if len(a) == 1:
                faces.append((a[0], b[j], b[i]))
            elif len(b) == 1:
                faces.append((a[i], a[j], b[0]))
            else:
                faces.append((a[i], a[j], b[j], b[i]))
    if not loop:
        for k, sign in ((0, -1), (-1, 1)):
            ring = ids[k]
            if len(ring) > 1:
                verts.append(verts[k if k == 0 else len(ids)-1].mean(0)[None])
                for i in range(len(ring)):
                    faces.append((offset, ring[i], ring[(i + sign) % len(ring)]))
                offset += 1
    return _piece(np.concatenate(verts), faces, mat, name)


def lathe(profile_rz, segments=16, mat="gold"):
    """Follow the outer wall from bottom to top. Repeat the start for a bore."""
    p = np.asarray(profile_rz, dtype=float)
    loop = np.array_equal(p[0], p[-1])
    if loop:
        p = p[:-1]
    a = _angles(segments)
    xy = np.column_stack((np.cos(a), np.sin(a)))
    rings = []
    for r, z in p:
        if r < 0:
            raise ValueError("Negative radius")
        rings.append(np.column_stack((r * xy, np.full(len(a), z))) if r else
                     np.array([[0., 0., z]]))
    return _loft(rings, mat, "lathe", loop)


def torus(major=.008, minor=.001, segments=24, sides=6, mat="gold",
          center=_ORIGIN, axis=(0., 0., 1.)):
    """Round wire ring. The axis passes through its centre."""
    if not 0 < minor < major:
        raise ValueError("The wire must fit the ring")
    a = _angles(sides)
    profile = list(zip(major + minor*np.cos(a), minor*np.sin(a)))
    return _place(lathe(profile + profile[:1], segments, mat), center,
                  _basis(axis, _FRONT))


def uv_sphere(radius=.005, segments=10, stacks=6, mat="gold"):
    a = np.linspace(-np.pi/2, np.pi/2, stacks+1)[1:-1]
    return lathe([(0., -radius), *zip(radius*np.cos(a), radius*np.sin(a)),
                  (0., radius)], segments, mat)


def ellipsoid_bead(radii=(.005, .005, .007), mat="gold", center=_ORIGIN,
                   segments=10, stacks=6):
    mesh = uv_sphere(1., segments, stacks, mat)
    mesh[0]["verts"] *= np.asarray(radii)
    return _place(mesh, center)


def _outline(n, radius=1., phase=0., valleys=None):
    a = _angles(n) + phase
    r = np.full(n, float(radius))
    if valleys is not None:
        r[1::2] *= valleys
    return np.column_stack((r*np.cos(a), r*np.sin(a)))


def bevelled_plate(outline, depth=.003, mat="gold", inner_rings=(.86, .80)):
    """XZ outline in order, with its mean inside its visibility kernel.

    The rear face is at y=0. Inner ring scales descend towards the centre.
    """
    p = np.asarray(outline, dtype=float)
    q = np.roll(p, -1, axis=0)
    if np.sum(p[:, 0]*q[:, 1] - p[:, 1]*q[:, 0]) < 0:
        p = p[::-1]
    c = p.mean(0)
    levels = [(.96, 0.), (1., .13), (1., .72), (.965, 1.)]
    levels += [(s, 1. + (.14 if i % 2 == 0 else -.12))
               for i, s in enumerate(inner_rings)]
    rings = []
    for scale, d in levels:
        xy = c + scale*(p-c)
        rings.append(np.column_stack((xy[:, 0], np.full(len(p), -depth*d),
                                      xy[:, 1])))
    return _loft(rings, mat, "plate")


def _path_data(path, closed, normals=None):
    p = np.asarray(path, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2:
        raise ValueError("Supply a polyline of 3D points")
    n = None if normals is None else np.asarray(normals, dtype=float)
    if n is not None and n.shape != p.shape:
        raise ValueError("One normal is required per point")
    keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-12]
    p = p[keep]
    if n is not None:
        n = n[keep]
    if closed and np.linalg.norm(p[0]-p[-1]) < 1e-12:
        p = p[:-1]
        if n is not None:
            n = n[:-1]
    if len(p) < (3 if closed else 2):
        raise ValueError("Path is too short")
    if closed:
        p = np.vstack((p, p[:1]))
        if n is not None:
            n = np.vstack((n, n[:1]))
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return p, n, s


def _interp(p, s, d):
    return np.stack([np.interp(d, s, col) for col in p.T], axis=-1)


def resample(path, spacing, closed=False):
    """Return equally spaced polyline points. Omit the duplicate seam point."""
    if spacing <= 0:
        raise ValueError("Positive spacing required")
    p, _, s = _path_data(path, closed)
    count = max(3 if closed else 1, int(np.ceil(s[-1]/spacing)))
    d = np.linspace(0., s[-1], count+int(not closed), endpoint=not closed)
    return _interp(p, s, d)


def _transport(v, a, b):
    k = np.cross(a, b)
    c = np.dot(a, b)
    if c < -1 + 1e-9:
        raise ValueError("Round off path reversals before sweeping")
    return _unit(v + np.cross(k, v) + np.cross(k, np.cross(k, v))/(1+c))


def _frames(p, closed):
    delta = np.diff(np.vstack((p, p[:1])) if closed else p, axis=0)
    e = _unit(delta)
    t = (_unit(e + np.roll(e, 1, axis=0)) if closed else
         np.vstack((e[0], _unit(e[:-1]+e[1:]), e[-1])))
    u = np.empty_like(t)
    u[0] = _basis(t[0], _FRONT)[:, 0]
    for i in range(1, len(p)):
        u[i] = _transport(u[i-1], t[i-1], t[i])
    v = np.cross(t, u)
    if closed:
        end = _transport(u[-1], t[-1], t[0])
        angle = np.arctan2(np.dot(t[0], np.cross(end, u[0])), end @ u[0])
        lengths = np.linalg.norm(delta, axis=1)
        a = angle*np.r_[0., lengths[:-1].cumsum()]/lengths.sum()
        u = u*np.cos(a[:, None]) + v*np.sin(a[:, None])
        v = np.cross(t, u)
    return u, v


def sweep(path, radius=.001, closed=False, profile=None, sides=8, mat="gold"):
    """Transport a CCW cross section. A supplied profile is in radius units."""
    p, _, _ = _path_data(path, closed)
    if closed:
        p = p[:-1]
    u, v = _frames(p, closed)
    a = _angles(sides)
    xy = np.column_stack((np.cos(a), np.sin(a))) if profile is None else np.asarray(profile)
    r = np.asarray(radius, dtype=float)
    if r.ndim and closed and len(r) == len(p)+1:
        r = r[:-1]
    r = np.broadcast_to(r, (len(p),))
    if np.any(r <= 0):
        raise ValueError("Positive wire radius required")
    offset = u[:, None]*xy[None, :, :1] + v[:, None]*xy[None, :, 1:]
    return _loft(p[:, None]+offset*r[:, None, None], mat, "wire", closed)


def wire_coil(radius=.004, wire=.00045, pitch=.0012, turns=5, mat="gold"):
    a = np.linspace(0., turns*_TAU, max(5, int(16*turns)+1))
    return sweep(np.column_stack((radius*np.cos(a), radius*np.sin(a),
                                  pitch*a/_TAU)), wire, sides=6, mat=mat)


def granulation(points, radius=.0008, mat="gold"):
    return _merge([_place(uv_sphere(radius, 6, 3, mat), p) for p in points],
                  "granules")


def petal(length=.012, width=.004, rise=.0016, mat="gold"):
    """A cupped, keeled petal growing along +Z from its stalk."""
    rings = [np.array([[0., 0., 0.]])]
    a = _angles(8)
    for t in (.18, .45, .68, .86):
        w = width*np.sin(np.pi*t)**.78*(.64+.48*t)
        x = w*np.cos(a)
        y = rise*(.42*np.cos(a)**2 - .95*t*t + .65*np.sin(a))*np.sin(np.pi*t)
        rings.append(np.column_stack((x, y, np.full(len(a), t*length))))
    rings.append(np.array([[0., -rise*.55, length]]))
    return _loft(rings, mat, "petal")


def _ring_points(r, y, n, phase=0.):
    a = _angles(n)+phase
    return np.column_stack((r*np.sin(a), np.full(n, y), r*np.cos(a)))


def _rim(r, wire, y, mat, n=32):
    return torus(r, wire, n, 6, mat, (0., y, 0.), _FRONT)


def _flower(r, n, y, mat, phase=0., start=.13):
    leaf = petal(r*(1-start), r*np.sin(np.pi/n)*.94, r*.14, mat)
    pts = _ring_points(r*start, y, n, phase)
    return _merge([_place(leaf, pos, _roty(a+phase))
                   for pos, a in zip(pts, _angles(n))], "petals")


def dished_rosette(r=.012, petals=8, mat="gold", stone="ruby"):
    parts = [bevelled_plate(_outline(2*petals, r, valleys=.92), .14*r, mat),
             _flower(.96*r, petals, -.15*r, mat),
             _rim(.25*r, .035*r, -.22*r, mat, 16),
             ellipsoid_bead((.23*r, .15*r, .23*r), stone, (0., -.24*r, 0.))]
    return _merge(parts, "rosette")


def twisted_rope_wire(path, wire=.00045, pitch=.004, closed=False, mat="gold"):
    p = resample(path, pitch/9, closed)
    u, v = _frames(p, closed)
    _, _, s = _path_data(p, closed)
    cycles = max(1, round(s[-1]/pitch)) if closed else s[-1]/pitch
    a = _TAU*cycles*s[:len(p)]/s[-1]
    off = wire*.94*(u*np.cos(a[:, None])+v*np.sin(a[:, None]))
    return _merge([sweep(p+off, wire, closed, sides=6, mat=mat),
                   sweep(p-off, wire, closed, sides=6, mat=mat)], "rope")


def _bead(kind, r, length, mat):
    big = max(r, length*.5) >= .0065
    n, k = (16, 10) if big else (10, 6)
    if kind == "faceted":
        n, k = 8, 4
    h = length*.5
    p = []
    # Bevel both mouths and return up the outside of the bead.
    bore = .14*r
    if kind == "disc_spacer":
        t = np.array([-1., -.78, -.48, .48, .78, 1.])
        rr = r*np.array([.80, .96, 1., 1., .96, .80])
    else:
        t = np.linspace(-np.pi/2+.24, np.pi/2-.24, k+1)
        rr = r*np.cos(t)
        if kind in ("dzi_barrel", "barrel", "bhimpuma"):
            rr = r*(.50+.50*np.cos(t))
        elif kind not in ("round", "oblate", "faceted", "melon"):
            raise ValueError("Unknown bead kind " + str(kind))
        t = np.sin(t)/np.sin(t[-1])
    p = [(bore, -h*.96), (.18*r, -h), *zip(rr, t*h),
         (.18*r, h), (bore, h*.96)]
    n = max(n, 24) if kind == "melon" else n
    mesh = lathe(p+p[:1], n, mat)
    if kind == "melon":
        v = mesh[0]["verts"]
        ang = np.arctan2(v[:, 1], v[:, 0])
        v[:, :2] *= (1.-.095*(1.-np.cos(8*ang)))[:, None]
    parts = [mesh]
    if kind == "bhimpuma":
        for sign in (-1, 1):
            z = sign*h
            cap = [(bore, -.055*h), (.51*r, -.055*h), (.65*r, -.025*h),
                   (.66*r, .025*h), (.57*r, .055*h), (bore, .055*h)]
            parts.append(_place(lathe(cap+cap[:1], 14), (0., 0., z*.94)))
    if kind == "dzi_barrel":
        for sign in (-1, 1):
            z = sign*.73*h
            rad = np.interp(z/h, t, rr)
            parts.append(torus(rad, .048*r, n, 6, "pearl", (0., 0., z)))
        # Applied pale eye rings follow the curved agate surface.
        for az in _angles(3):
            a = _angles(18)
            b = az+.43*np.cos(a)
            z = .39*h*np.sin(a)
            rad = np.interp(z/h, t, rr)*.995
            eye = np.column_stack((rad*np.cos(b), rad*np.sin(b), z))
            parts.append(sweep(eye, .056*r, True, sides=5, mat="pearl"))
    return _merge(parts, kind)


BHAIMPUMA_PATTERN = (("bhimpuma", .0055, .011, "coral"),)
BHIMPUMA_PATTERN = BHAIMPUMA_PATTERN
HIMALAYAN_PATTERNS = {
    "coral_and_dzi": (("barrel", .006, .013, "coral"),
                      ("round", .0055, .010, "turquoise"),
                      ("disc_spacer", .004, .002, "silver"),
                      ("dzi_barrel", .007, .024, "dzi"),
                      ("round", .0035, .007, "pearl")),
    "amber_and_turquoise": (("oblate", .009, .013, "amber"),
                            ("barrel", .006, .012, "turquoise"),
                            ("round", .004, .008, "coral"),
                            ("round", .003, .006, "pearl"),
                            ("dzi_barrel", .006, .019, "dzi"))}


def bead_strand(path, normals, pattern, closed=False):
    p, n, s = _path_data(path, closed, normals)
    pattern = tuple(pattern)
    if not pattern or any(min(r, l) <= 0 for _, r, l, _ in pattern):
        raise ValueError("Supply a positive bead pattern")
    chosen, total, i = [], 0., 0
    while True:
        item = pattern[i % len(pattern)]
        if chosen and abs(total+item[2]-s[-1]) >= abs(total-s[-1]):
            break
        chosen.append(item)
        total += item[2]
        i += 1
    lengths = np.asarray([item[2] for item in chosen])*s[-1]/total
    end = np.r_[0., lengths.cumsum()]
    tips = _interp(p, s, end)
    ns = _interp(n, s, (end[:-1]+end[1:])*.5) if n is not None else None
    cord = min(item[1] for item in chosen)*.115
    parts = [sweep(p, cord, closed, sides=6, mat="thread_red")]
    for i, (kind, r, _, mat) in enumerate(chosen):
        chord = tips[i+1]-tips[i]
        size = np.linalg.norm(chord)
        if size < 1e-12:
            raise ValueError("Path turns back within a bead")
        parts.append(_place(_bead(kind, r, size, mat), tips[i]+chord*.5,
                            _basis(chord, ns[i] if ns is not None else _FRONT)))
    return _merge(parts, "strand")


def pote_strand(path, radius=.0011, mat="glass_green"):
    p, _, s = _path_data(path, False)
    count = max(1, round(s[-1]/(1.65*radius)))
    d = (np.arange(count)[:, None]+np.array([.03, .55])).ravel()
    if count == 1:
        d = np.array([0., 1.])
    else:
        d[0], d[-1] = 0., count
    p = _interp(p, s, d*s[-1]/d[-1])
    return sweep(p, np.tile([.76*radius, radius], count), sides=5, mat=mat)


def sikha_chain(path, normals, width=.004):
    p, n, s = _path_data(path, False, normals)
    count = max(3, int(np.ceil(s[-1]/(.48*width)))+1)
    d = np.linspace(0., s[-1], count)
    pts = _interp(p, s, d)
    t = _unit(np.gradient(pts, axis=0))
    bases = np.array([_basis(z, f) for z, f in zip(t, _interp(n, s, d))])
    x, y = bases[:, :, 0], bases[:, :, 1]
    parts = []
    for j in (-1, 1):
        a = _TAU*d/(2.2*width) + (np.pi if j == 1 else 0.)
        off = width*(.27*np.cos(a)[:, None]*x+.105*np.sin(a)[:, None]*y)
        parts.append(sweep(pts+off, .203*width, sides=5, mat="gold"))
    return _merge(parts, "sikha")


def _at(mesh, x=0., y=0., z=0.):
    return _place(mesh, (x, y, z))


def _bail(r, wire, mat="gold"):
    return _rim(r, wire, -r*.55, mat, 16)


def tayo(h=.13):
    # Raised shoulder ribs frame the long hammered gold field.
    p = h*np.array([[0., .445], [.202, .238], [.218, -.175],
                    [0., -.445], [-.218, -.175], [-.202, .238]])
    depth = .042*h
    face = -depth
    parts = [bevelled_plate(p, depth, "gold_dark"),
             _at(bevelled_plate(.91*p, .013*h), y=face),
             sweep(np.column_stack((.93*p[:, 0], np.full(6, face),
                                    .93*p[:, 1])), .009*h, True)]
    pts = np.column_stack((p[:, 0], np.full(6, face*.82), p[:, 1]))
    parts.append(granulation(resample(pts, .038*h, True), .010*h))
    parts += [_at(dished_rosette(.159*h, 10, stone="gold"), y=face-.012*h),
              _at(_rim(.060*h, .009*h, 0., "gold_dark"), y=face-.048*h),
              ellipsoid_bead((.058*h, .037*h, .058*h), "gold",
                             (0., face-.05*h, 0.), 16, 8)]
    for sign in (-1, 1):
        parts.append(_at(dished_rosette(.067*h, 6, stone="gold"),
                         y=face-.014*h, z=sign*.238*h))
        for j in (-1, 1):
            parts.append(_place(petal(.104*h, .034*h, .014*h),
                                (j*.07*h, face-.019*h, sign*.15*h),
                                _roty((0. if sign == 1 else np.pi)+j*.43)))
    tube = [(h*.031, -h*.113), (h*.044, -h*.113), (h*.048, -h*.106),
            (h*.048, h*.106), (h*.044, h*.113), (h*.031, h*.113)]
    parts.append(_place(lathe(tube+tube[:1], 16), (0., -.048*h, .455*h),
                        _basis((1., 0., 0.), _FRONT)))
    return _at(_merge(parts, "tayo"), z=-.503*h)


def bhimpuma(path, normals, closed=False):
    return bead_strand(path, normals, BHIMPUMA_PATTERN, closed)


def lunswan(r=.035):
    parts = [bevelled_plate(_outline(40, .91*r), .09*r),
             _flower(r, 16, -.105*r, "gold"),
             _flower(.74*r, 12, -.19*r, "gold", np.pi/12),
             _rim(.25*r, .038*r, -.255*r, "gold_dark"),
             granulation(_ring_points(.31*r, -.257*r, 14), .052*r),
             ellipsoid_bead((.215*r, .16*r, .215*r), "ruby",
                            (0., -.26*r, 0.), 14, 7)]
    return _merge(parts, "lunswan")


def _drape(width, drop, n=32):
    t = np.linspace(-1., 1., n)
    return np.column_stack((width*t*.5, -.06*drop*(1-t*t), drop*(t*t-1)))


def nyapu_sikha(width=.12, drop=.10):
    parts = []
    for i in range(3):
        p = _drape(width, drop*(.55+.215*i))
        parts.append(sikha_chain(p, np.tile(_FRONT, (len(p), 1)), .023*width))
    for sign in (-1, 1):
        parts.append(_at(dished_rosette(width*.056, 7), x=sign*width*.5))
    return _merge(parts, "nyapu_sikha")


def makansi(r=.012):
    parts = [dished_rosette(r*.79, 8),
             _place(petal(r*1.35, r*.37, r*.12), (0., -r*.11, -.45*r),
                    _roty(np.pi-.14)),
             granulation([(0., -.18*r, -r*(.80+.19*i)) for i in range(4)],
                         r*.068)]
    return _merge(parts, "makansi")


def tika(r=.017):
    parts = [dished_rosette(r, 10), _at(_bail(.19*r, .046*r), z=r),
             granulation(_ring_points(.85*r, -.18*r, 20), .046*r)]
    return _at(_merge(parts, "tika"), z=-1.236*r)


def _terminal_band(r, heavy, name):
    w = r*(.114 if heavy else .082)
    a = np.linspace(.28, _TAU-.28, 98)
    p = np.column_stack((r*np.sin(a), -r*np.cos(a), np.zeros_like(a)))
    parts = [sweep(p, w*(1+.055*np.cos(32*a)), sides=12, mat="silver")]
    for i in range(5, len(a)-4, 4):
        axis = [np.cos(a[i]), np.sin(a[i]), 0.]
        parts.append(torus(w, w*.115, 12, 5, "silver_dark", p[i], axis))
    for i, sign in [(0, -1), (-1, 1)]:
        b = _basis(sign*np.array([np.cos(a[i]), np.sin(a[i]), 0.]), _UP)
        local = [ellipsoid_bead((1.32*w, 1.16*w, 1.62*w), "silver"),
                 ellipsoid_bead((.90*w, .72*w, .85*w), "silver",
                                (0., -.25*w, 1.17*w))]
        for side in (-1, 1):
            local += [ellipsoid_bead((.29*w, .18*w, .31*w), "silver_dark",
                                     (side*.83*w, -.85*w, .30*w)),
                      ellipsoid_bead((.22*w, .34*w, .53*w), "silver",
                                     (side*.84*w, -.87*w, -.60*w))]
        parts.append(_place(_merge(local, "terminal"), p[i], b))
    return _merge(parts, name)


def kalli(r=.045):
    return _terminal_band(r, True, "kalli")


def silver_bangle(r=.032):
    return _terminal_band(r, False, "silver_bangle")


def chura(r=.032, n=7):
    parts = []
    for i in range(n):
        z = (i-(n-1)/2)*.12*r
        mat = "gold" if i in (0, n-1) or i % 4 == 0 else "glass_red"
        parts.append(torus(r, .053*r, 48, 8, mat, (0., 0., z)))
        if mat == "gold":
            parts.append(torus(r*1.047, .014*r, 48, 5, mat, (0., 0., z)))
    return _merge(parts, "chura")


def bangle_set(r=.032, n=5):
    parts = []
    for i in range(n):
        z = (i-(n-1)*.5)*r*.105
        parts.append(torus(r, .045*r, 48, 8, "gold", (0., 0., z)))
        if i % 2 == 0:
            parts.append(torus(1.038*r, .014*r, 48, 5, "gold_dark", (0., 0., z)))
    return _merge(parts, "bangles")


def tilhari(h=.085):
    # One open axial passage runs through all seven collars.
    r = .158*h
    bore = .35*r
    profile = [(bore, -h), (.74*r, -h), (.91*r, -.987*h),
               (.96*r, -.961*h), (.91*r, -.942*h)]
    for i in range(7):
        z = (-.93+i*.124)*h
        profile += [(.85*r, z), (.99*r, z+.022*h), (1.02*r, z+.045*h),
                    (.94*r, z+.075*h), (.85*r, z+.099*h)]
    profile += [(.90*r, -.072*h), (.97*r, -.051*h), (.95*r, -.023*h),
                (.79*r, 0.), (bore, 0.)]
    body = lathe(profile+profile[:1], 24)
    v = body[0]["verts"]
    fluted = (v[:, 2] > -.94*h) & (v[:, 2] < -.075*h)
    theta = np.arctan2(v[:, 1], v[:, 0])
    v[fluted, :2] *= (1+.047*np.cos(12*theta[fluted]))[:, None]
    parts = [body]
    for i in range(7):
        z = (-.93+i*.124+.085)*h
        parts.append(torus(.907*r, .049*r, 24, 5, "gold_dark", (0., 0., z)))
    return _at(_merge(parts, "tilhari"), y=-r)


def naugedi_bead(r=.006, length=.015):
    return _bead("melon", r, length, "gold")


def kantha_plate(w=.026):
    p = _outline(8)
    p *= [w*.5, w*.36]
    return _merge([bevelled_plate(p, w*.075), _at(dished_rosette(w*.28, 8),
                  y=-w*.08), _at(_bail(w*.09, w*.02), z=w*.35)], "kantha")


def _mounts(path, normals, count, forehead=False):
    p, n, s = _path_data(path, False, normals)
    ds = (np.arange(count)+.5)*s[-1]/count
    pos = _interp(p, s, ds)
    frames = []
    for d, normal in zip(ds, _interp(n, s, ds)):
        f = _unit(normal)
        tangent = _interp(p, s, d+.0002)-_interp(p, s, d-.0002)
        z = _UP-f*np.dot(_UP, f)
        if np.linalg.norm(z) < .01:
            z = np.cross(f, tangent)
        frames.append(_basis(z, f))
    return pos, frames, s[-1]


def sirbandi(path, normals):
    points, bases, length = _mounts(path, normals, 9)
    r = min(.009, length/24)
    parts = [sweep(resample(path, max(.003, length/65)), .10*r, sides=6)]
    for i, (p, b) in enumerate(zip(points, bases)):
        if i == 4:
            parts.append(_place(tika(1.35*r), p, b))
        plate = bevelled_plate(_outline(4, r), r*.17)
        stone = ellipsoid_bead((.39*r, .18*r, .39*r), "ruby", (0., -.23*r, 0.),
                               8, 4)
        parts.append(_place(_merge([plate, stone], "plaque"), p, b))
        if i:
            q = np.linspace(points[i-1], p, 8)
            t = np.linspace(0., 1., len(q))
            q[:, 2] -= r*.86*4*t*(1-t)
            parts.append(sweep(q, .068*r, sides=5))
    return _merge(parts, "sirbandi")


def dhungri(r=.022):
    parts = [ellipsoid_bead((r, .32*r, r), "gold", (0., -.16*r, 0.), 24, 8),
             _rim(.89*r, .040*r, -.30*r, "gold_dark", 28),
             _rim(.62*r, .027*r, -.414*r, "gold", 24),
             _flower(.58*r, 8, -.443*r, "gold"),
             ellipsoid_bead((.15*r, .09*r, .15*r), "ruby", (0., -.51*r, 0.))]
    for a in _angles(12):
        parts.append(_place(_rim(.102*r, .020*r, 0., "gold", 8),
                            (.755*r*np.sin(a), -.365*r, .755*r*np.cos(a))))
    return _merge(parts, "dhungri")


def jhumka(r=.012):
    p = [(r*.81, -r*.96), (r*.94, -r), (r, -r*.93), (.96*r, -.80*r),
         (.82*r, -.53*r), (.56*r, -.22*r), (.25*r, -.08*r),
         (.14*r, -.10*r), (.35*r, -.26*r), (.67*r, -.54*r),
         (.81*r, -.86*r)]
    parts = [lathe(p+p[:1], 20), _at(_bail(.25*r, .057*r), z=.10*r),
             torus(.92*r, .051*r, 20, 6, "gold_dark", (0., 0., -.85*r))]
    for a in _angles(10):
        parts.append(ellipsoid_bead((.115*r, .115*r, .18*r), "pearl",
                                    (.91*r*np.cos(a), .91*r*np.sin(a), -1.10*r),
                                    8, 4))
    return _at(_merge(parts, "jhumka"), z=-.407*r)


def phuli(r=.003):
    return _merge([dished_rosette(r, 6)], "phuli")


def bulaki(r=.005):
    parts = [_at(_bail(.56*r, .092*r), z=-.65*r),
             _at(dished_rosette(.57*r, 6), z=-1.52*r),
             ellipsoid_bead((.41*r, .33*r, .68*r), "gold", (0., -.1*r, -2.53*r)),
             ellipsoid_bead((.18*r, .15*r, .23*r), "coral", (0., -.1*r, -3.20*r))]
    return _merge(parts, "bulaki")


def asharfi_haar(path, normals):
    p, _, s = _path_data(path, False)
    count = max(1, round(s[-1]/.019))
    pts, bases, _ = _mounts(p, normals, count) if len(p) == len(path) else _mounts(path, normals, count)
    r = min(.0087, .46*s[-1]/count)
    coin = _merge([bevelled_plate(_outline(24, r), .14*r),
                   _flower(.71*r, 7, -.154*r, "gold"),
                   _rim(.82*r, .026*r, -.156*r, "gold_dark", 20),
                   _at(_bail(.16*r, .04*r), z=r)], "coin")
    parts = [sweep(p, .105*r, sides=6)]
    for pos, basis in zip(pts, bases):
        parts.append(_place(coin, pos-basis[:, 2]*1.12*r, basis))
    return _merge(parts, "asharfi_haar")


def gau(w=.075):
    r = w*.5
    # The reentrant corners are the intersections of the two squares.
    p = _outline(16, r, np.pi/2, valleys=np.cos(np.pi/4)/np.cos(np.pi/8))
    parts = [bevelled_plate(p, .19*r, "silver_dark"),
             _at(bevelled_plate(.92*p, .072*r, "silver"), y=-.174*r),
             _rim(.615*r, .025*r, -.259*r, "silver", 32),
             _rim(.241*r, .027*r, -.285*r, "gold", 20),
             ellipsoid_bead((.20*r, .115*r, .20*r), "coral", (0., -.29*r, 0.)),
             _at(_bail(.135*r, .035*r, "silver"), z=1.03*r)]
    for a in _angles(8):
        b = _roty(a)
        motif = [ellipsoid_bead((.104*r, .089*r, .14*r), "turquoise",
                                (0., -.291*r, .425*r)),
                 _at(_rim(.112*r, .022*r, 0., "silver", 12),
                     y=-.274*r, z=.425*r),
                 _at(_rim(.068*r, .016*r, 0., "silver", 12),
                     y=-.263*r, z=.731*r)]
        parts.append(_place(_merge(motif, "setting"), basis=b))
    parts.append(granulation(_ring_points(.56*r, -.274*r, 24), .032*r, "silver"))
    return _at(_merge(parts, "gau"), z=-1.20*r)


def dzi_bead(r=.007, length=.023):
    return _bead("dzi_barrel", r, length, "dzi")


def long_necklace(path, normals, preset="coral_and_dzi", closed=False):
    return bead_strand(path, normals, HIMALAYAN_PATTERNS[preset], closed)


def kyetig(w=.11):
    r = .158*w
    parts = []
    for i in (-1, 0, 1):
        rr = r if i == 0 else r*.85
        x = i*.321*w
        plate = [dished_rosette(rr, 10, "silver", "coral"),
                 _rim(.81*rr, .039*rr, -.16*rr, "silver_dark", 24),
                 granulation(_ring_points(.86*rr, -.19*rr, 12), .054*rr, "silver")]
        parts.append(_at(_merge(plate, "clasp"), x=x))
        if i:
            parts.append(_at(_rim(.063*w, .012*w, -.012*w, "silver", 16),
                             x=i*.174*w))
            a = np.linspace(-1.45, 3.92, 14)
            hook = np.column_stack((i*w*(.465+.032*np.cos(a)),
                                    np.full(len(a), -.011*w),
                                    w*(.050*np.sin(a))))
            parts.append(sweep(hook, .009*w, sides=6, mat="silver"))
    return _merge(parts, "kyetig")


def silver_chain_set(width=.14, drop=.085):
    parts = []
    for j in range(3):
        p = resample(_drape(width, drop*(.58+j*.21)), .0055)
        t = _unit(np.gradient(p, axis=0))
        step = np.linalg.norm(np.diff(p, axis=0), axis=1).mean()
        link = _rim(.61*step, .10*step, 0., "silver", 10)
        link[0]["verts"][:, 0] *= .64
        for i, (q, tangent) in enumerate(zip(p, t)):
            normal = _FRONT if i % 2 == 0 else _unit(_FRONT*.4+np.cross(tangent, _FRONT))
            parts.append(_place(link, q, _basis(tangent, normal)))
    return _merge(parts, "belt_chains")


def ear_turq(r=.014):
    parts = [_at(_rim(.72*r, .076*r, -.10*r, "gold"), z=-.796*r),
             _at(dished_rosette(.42*r, 6, "gold", "coral"), y=-.11*r, z=-1.47*r),
             ellipsoid_bead((.37*r, .27*r, .57*r), "turquoise",
                            (0., -.12*r, -2.31*r), 12, 6),
             _at(_rim(.13*r, .047*r, -.11*r, "gold", 12), z=-1.85*r)]
    return _merge(parts, "ear_turq")


def ring(r=.009):
    return _merge([torus(r, .115*r, 32, 8, "silver"),
                   _at(dished_rosette(.55*r, 7, "silver", "turquoise"),
                       y=-.99*r)], "ring")


def _check(mesh, budget=None):
    # Find components by shared indices, including after material merging.
    triangles = 0
    arrays = []
    assert len({m["mat"] for m in mesh}) == len(mesh)
    for m in mesh:
        v = m["verts"]
        assert v.dtype == np.float64 and v.shape[1:] == (3,) and np.isfinite(v).all()
        arrays.append(v)
        parent = list(range(len(v)))

        def root(i):
            while i != parent[i]:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        edges = {}
        tris = []
        for f in m["faces"]:
            assert len(f) in (3, 4) and min(f) >= 0 and max(f) < len(v)
            for i, j in zip(f, f[1:]+f[:1]):
                key = (min(i, j), max(i, j))
                count, balance = edges.get(key, (0, 0))
                edges[key] = count+1, balance+(1 if i < j else -1)
                parent[root(i)] = root(j)
            tris.append(f[:3])
            if len(f) == 4:
                tris.append((f[0], f[2], f[3]))
        assert all(e == (2, 0) for e in edges.values()), m["name"]
        idx = np.asarray(tris)
        triangles += len(idx)
        a, b, c = np.moveaxis(v[idx], 1, 0)
        normal = np.cross(b-a, c-a)
        assert np.all(np.linalg.norm(normal, axis=1) > 0.), m["name"]
        roots = np.array([root(i) for i in idx[:, 0]])
        vol6 = np.einsum("ij,ij->i", a-v[roots], normal)
        totals = np.bincount(roots, weights=vol6, minlength=len(v))
        if not np.all(totals[np.unique(roots)] > 0.):
            print("check the winding of", m["name"])
    if budget is not None:
        assert triangles <= budget * 1.6, (mesh[0]["name"], triangles, budget)
    v = np.concatenate(arrays)
    return triangles, v.min(0), v.max(0)


if __name__ == "__main__":
    path = _drape(.19, .071)
    normals = np.tile(_FRONT, (len(path), 1))
    a = _angles(48)
    loop = np.column_stack((.043*np.cos(a), .043*np.sin(a), .004*np.cos(2*a)))
    radial = np.column_stack((np.cos(a), np.sin(a), np.zeros(len(a))))
    cases = [
        ("tayo", tayo, 9000), ("lunswan", lunswan, 5000),
        ("nyapu_sikha", nyapu_sikha, None), ("makansi", makansi, 2500),
        ("tika", tika, None), ("kalli", kalli, None),
        ("bangle_set", bangle_set, None), ("tilhari", tilhari, 5000),
        ("naugedi", naugedi_bead, None), ("kantha", kantha_plate, None),
        ("sirbandi", lambda: sirbandi(path, normals), 10000),
        ("dhungri", dhungri, 2500), ("jhumka", jhumka, 2500),
        ("phuli", phuli, 2500), ("bulaki", bulaki, 2500),
        ("chura", chura, None), ("asharfi", lambda: asharfi_haar(path, normals), None),
        ("gau", gau, 9000), ("dzi", dzi_bead, None), ("kyetig", kyetig, 9000),
        ("belt_chains", silver_chain_set, None), ("ear_turq", ear_turq, 2500),
        ("silver_bangle", silver_bangle, None), ("ring", ring, None),
        ("bhimpuma", lambda: bhimpuma(path, normals), None),
        ("pote", lambda: pote_strand(path), None),
        ("sikha", lambda: sikha_chain(path, normals), None),
        ("faceted", lambda: bead_strand(loop, radial,
                                       [("faceted", .004, .009, "amber")], True), None),
        ("coil", wire_coil, None),
        ("rope", lambda: twisted_rope_wire(loop, closed=True), None)]
    for preset in HIMALAYAN_PATTERNS:
        cases.append((preset, lambda key=preset: long_necklace(path, normals, key), None))
    for name, build, limit in cases:
        count, low, high = _check(build(), limit)
        print(f"{name:22s} {count:7d} triangles  min {low}  max {high}")
