"""Nepali dress ornaments in metres. Requires NumPy and ornaments.py.

X points to the wearer's left, Z points up, and the display face looks
towards -Y. Hanging pieces start at their top attachment. The brooch and
flower spray start at the centre of their back. Path ornaments use the
supplied centre line and surface normals.

All meshes use the material names and mesh dictionary format of ornaments.py.
"""

import numpy as np

from ornaments import (
    _FRONT, _UP, _angles, _basis, _check, _interp, _loft, _merge,
    _outline, _path_data, _place, _roty, _unit,
    bevelled_plate, ellipsoid_bead, granulation, lathe, petal, sweep, torus,
)


def _positive(*dimensions):
    if any(not np.isfinite(d) or d <= 0 for d in dimensions):
        raise ValueError("Dimensions must be finite and positive")


def _face_lathe(profile, segments, mat="gold", pos=(0., 0., 0.)):
    return _place(lathe(profile, segments, mat), pos, _basis(_FRONT, _UP))


def _face_ring(r, wire, pos, mat="gold", segments=24, sides=6):
    return torus(r, wire, segments, sides, mat, pos, _FRONT)


def _circle(r, y, n, phase=0.):
    a = _angles(n) + phase
    return np.column_stack((r*np.sin(a), np.full(n, y), r*np.cos(a)))


def _stone(rx, depth, rz, pos, mat, segments=12, stacks=5):
    return ellipsoid_bead((rx, depth, rz), mat, pos, segments, stacks)


def _tube(length, outer, inner, pos, axis, mat="gold", segments=12):
    """Short sleeve with an open bore and rolled lips."""
    half = .5*length
    b = min(.24*(outer-inner), .09*length)
    profile = [(inner, -half+b), (inner+b, -half), (outer-b, -half),
               (outer, -half+b), (outer, half-b), (outer-b, half),
               (inner+b, half), (inner, half-b)]
    return _place(lathe(profile+profile[:1], segments, mat), pos,
                  _basis(axis, _FRONT))


def _spindle(w, h, z):
    # A shallow keel catches a continuous highlight from tip to tip.
    rings = [np.array([[-w*.5, -h*.061, z]])]
    a = _angles(20)
    for t in (-.97, -.88, -.72, -.50, -.26, 0., .26, .50, .72, .88, .97):
        breadth = (1.-t*t)**.72
        y = h*.060*np.cos(a)*(1.+.12*np.abs(np.cos(a))**8)
        rings.append(np.column_stack((np.full(len(a), .5*w*t),
                                      -h*.068 + breadth*y,
                                      z + h*breadth*np.where(np.sin(a) > 0, .045, .270)*np.sin(a))))
    rings.append(np.array([[w*.5, -h*.061, z]]))
    return _loft(rings, "gold", "spindle")


def tayo2(w=.085, h=.085):
    """Horizontal spindle with a chased fan, coral fringe and two string loops."""
    _positive(w, h)
    z = -.462*h
    parts = [_spindle(w, h, z)]
    crown = np.array([[-.057, -.627], [-.066, -.524], [-.111, -.345],
                      [-.182, -.166], [-.173, -.137], [-.110, -.122],
                      [0., -.112], [.110, -.122], [.173, -.137], [.182, -.166],
                      [.111, -.345], [.066, -.524], [.057, -.627]])
    low = lambda v: -.112 + .60*(v + .112)     # a short top
    crown[:, 1] = low(crown[:, 1])
    crown = crown * [1.25*w, h]
    parts.append(bevelled_plate(crown, .041*h, "gold", (.94, .89)))

    # Staggered scallops follow the widening face of the crown.
    for row, count in enumerate((2, 3, 3, 4, 4, 5, 5)):
        t = row/6.
        zz = h*low(-.514 + .337*t)
        half = 1.25*w*(.047+.088*t)
        cell = 2*half/count
        for i in range(count):
            a = np.linspace(-1., 1., 7)
            xx = -half+(i+.5)*cell
            points = np.column_stack((xx+.47*cell*a,
                                      h*(-.0405-.003*(1-a*a)),
                                      zz-.021*h*(1-a*a)))
            parts.append(sweep(points, .0040*min(w, h), sides=5))
    for sign in (-1, 1):
        line = np.array([[.050, -.045, -.555], [.072, -.045, -.465],
                         [.106, -.045, -.345], [.158, -.045, -.193]])
        line[:, 2] = low(line[:, 2])
        line[:, 0] *= 1.25
        line *= [sign*w, h, h]
        parts.append(sweep(line, .0052*min(w, h), sides=6))
        outer = .050*h
        wire = .009*h
        parts.append(_face_ring(outer, wire, (sign*.100*w, -.017*h, -(outer+wire)),
                                segments=16))
        parts.append(_stone(.024*w, .014*h, .027*h,
                            (sign*.101*w, -.030*h, -.119*h), "gold_dark"))
    for i in range(11):
        t = (i-5)/5.
        rad = (.016 if i % 2 else .013)*min(w, h)
        pos = (t*.163*w, -.046*h, (-.127-.028*t*t)*h)
        parts.append(_stone(rad, .86*rad, rad, pos, "coral" if i % 2 else "gold",
                            8, 4))
    for i in (-1, 0, 1):
        parts.append(_stone(.023*w, .018*h, .024*h,
                            (i*.044*w, -.087*h, z+h*(.095+.013*abs(i))),
                            "coral", 10, 5))
    for i in range(-2, 3):
        x = .109*w*i
        top = z-h*.262*(1-(2*x/w)**2)**.72
        major = h*(.047-.003*abs(i))
        wire = .006*h
        parts.append(_face_ring(major, wire, (x, -.057*h, top-major),
                                segments=14))
        drop_z = top-2*major
        parts += [_stone(.023*w, .021*h, .042*h, (x, -.058*h, drop_z-.032*h),
                         "coral", 10, 5),
                  _stone(.015*w, .014*h, .012*h, (x, -.058*h, drop_z-.072*h),
                         "gold", 8, 4)]
    # chased ribs open like a fan over the belly, with a row of grains above them
    for t in np.linspace(-.80, .80, 13):
        q = np.linspace(.12, .93, 9)
        tt = t*(.72+.28*q)
        br = (1.-tt*tt)**.72
        y = -h*(.068+.0665*br*np.sqrt(1.-q*q)) - .003*h
        parts.append(sweep(np.column_stack((.5*w*tt, y, z-h*.270*br*q)), .0058*h, sides=5))
    for t in np.linspace(-.84, .84, 23):
        br = (1.-t*t)**.72
        parts.append(_stone(.0085*h, .0085*h, .0085*h, (.5*w*t, -h*(.070+.064*br), z-.012*h), "gold", 6, 4))
    return _merge(parts, "tayo2")


def _rope_rim(r, wire, y, turns=24):
    # Rotate the oval lobes of the wire section around the rim.
    a = _angles(turns*6)
    b = _angles(8)
    radial = np.column_stack((np.sin(a), np.zeros(len(a)), np.cos(a)))
    center = r*radial + (0., y, 0.)
    phase = b[None, :] + turns*a[:, None]
    amplitude = wire*(.84+.22*np.cos(2*b))
    rings = (center[:, None] + radial[:, None]*(amplitude*np.cos(phase))[..., None]
             + np.array([0., -1., 0.])*(amplitude*np.sin(phase))[..., None])
    # Radial cross outward-face direction points along the ring tangent.
    return _loft(rings, "gold", "rope", True)


def _stamped_flower(r, pos):
    a = _angles(12)
    lobe = np.where(np.arange(12) % 2, .66, 1.)
    rings = []
    for size, height in ((.84, 0.), (1., .20), (.71, .34), (.27, .23)):
        rr = r*size*lobe
        rings.append(np.column_stack((rr*np.cos(a), -r*(height+.08*size*lobe),
                                      rr*np.sin(a))))
    return _place(_loft(rings, "gold", "flower"), pos)


def lunswan2(r=.026):
    """Gold flower brooch with a rope edge and a garnet-red cabochon."""
    _positive(r)
    parts = [_face_lathe([(0., 0.), (.91*r, 0.), (.98*r, .036*r),
                          (.98*r, .089*r), (.92*r, .129*r),
                          (.54*r, .111*r), (0., .151*r)], 40, "gold_dark"),
             _rope_rim(.95*r, .047*r, -.118*r, 18),
             _face_ring(.514*r, .023*r, (0., -.138*r, 0.))]
    for pos in _circle(.729*r, -.141*r, 14):
        parts.append(_stamped_flower(.168*r, pos))
        parts.append(_stone(.039*r, .027*r, .039*r, pos+[0., -.053*r, 0.],
                            "gold", 6, 3))
    parts.append(granulation(_circle(.837*r, -.147*r, 14, np.pi/14), .040*r))
    parts.append(granulation(_circle(.471*r, -.153*r, 26), .049*r))
    for a in _angles(8):
        blade = petal(.253*r, .098*r, .065*r)
        parts.append(_place(blade, (.17*r*np.sin(a), -.156*r, .17*r*np.cos(a)),
                            _roty(a)))
    parts += [_face_ring(.231*r, .032*r, (0., -.190*r, 0.), segments=20),
              _stone(.216*r, .129*r, .216*r, (0., -.204*r, 0.), "ruby", 16, 6)]
    return _merge(parts, "lunswan2")


def earring_drop(h=.040):
    """Open shepherd hook with a pearl and a pointed faceted pendant."""
    _positive(h)
    wire = .012*h
    a = np.linspace(0., np.pi, 17)
    arch = np.column_stack((np.zeros(len(a)), -.103*np.cos(a),
                            -.170+.158*np.sin(a)))
    path = h*np.vstack(([[0., -.117, -.410], [0., -.106, -.311]], arch,
                        [[0., .103, -.226], [0., .118, -.304],
                         [0., .146, -.375]]))
    parts = [sweep(path, wire*np.r_[.8, np.ones(len(path)-2), .64], sides=8),
             _stone(.083*h, .081*h, .087*h, (0., -.117*h, -.432*h),
                    "pearl", 12, 6),
             _face_ring(.038*h, .009*h, (0., -.118*h, -.537*h), segments=14)]
    profile = [(0., -.999*h), (.035*h, -.957*h), (.090*h, -.865*h),
               (.115*h, -.777*h), (.107*h, -.705*h), (.063*h, -.619*h),
               (.022*h, -.569*h), (0., -.558*h)]
    gem = lathe(profile, 10)
    v = gem[0]["verts"]
    for z, angle in ((-.865, .19), (-.777, .26), (-.705, .14)):
        sel = np.isclose(v[:, 2], z*h, rtol=1e-10, atol=0.)
        x, y = v[sel, 0].copy(), v[sel, 1].copy()
        v[sel, 0] = x*np.cos(angle)-y*np.sin(angle)
        v[sel, 1] = x*np.sin(angle)+y*np.cos(angle)
    # Split the twisted belts into planar facets.
    faces = []
    for f in gem[0]["faces"]:
        if len(f) == 4:
            faces.extend(((f[0], f[1], f[2]), (f[0], f[2], f[3])))
        else:
            faces.append(f)
    gem[0]["faces"] = faces
    parts.append(_place(gem, (0., -.118*h, 0.)))
    return _merge(parts, "earring_drop")


def madwari(r=.030):
    """Dished fluted earring with two concentric courses of granulation."""
    _positive(r)
    a = _angles(48)
    flute = (.5+.5*np.cos(16*a))**1.4
    rings = [np.array([[0., 0., 0.]])]
    for rr, d, amp in ((.89, .009, 0.), (.975, .037, 0.), (1., .071, 0.),
                       (.978, .097, 0.), (.88, .106, .008), (.69, .124, .047),
                       (.51, .163, .058), (.34, .208, .016), (.22, .237, 0.)):
        rings.append(r*np.column_stack((rr*np.cos(a), -d-amp*flute, rr*np.sin(a))))
    rings.append(np.array([[0., -.239*r, 0.]]))
    parts = [_loft(rings, "gold", "fluted_dish"),
             granulation(_circle(.885*r, -.119*r, 32), .038*r),
             granulation(_circle(.329*r, -.226*r, 16), .039*r),
             _face_ring(.198*r, .026*r, (0., -.246*r, 0.), "gold_dark", 16),
             _stone(.17*r, .096*r, .17*r, (0., -.251*r, 0.), "ruby", 12, 5)]
    return _place(_merge(parts, "madwari"), (0., 0., -r))


def _band_frame(tangent, normal):
    front = _unit(normal)
    x = tangent - np.dot(tangent, front)*front
    if np.linalg.norm(x) < 1e-10:
        raise ValueError("The band tangent is parallel to its surface normal")
    x = _unit(x)
    z = np.cross(x, -front)
    if np.dot(z, _UP) < -1e-8:
        x, z = -x, -z
    return np.column_stack((x, -front, z))


def _sample_band(path, normals, pitch):
    p, n, s = _path_data(path, False, normals)
    if n is None:
        raise ValueError("Surface normals are required")
    count = max(1, int(np.floor(s[-1]/pitch+.5)))
    d = (np.arange(count)+.5)*s[-1]/count
    step = s[-1]/count
    half = .5*step
    chord = _interp(p, s, d+half)-_interp(p, s, d-half)
    frames = [_band_frame(t, f) for t, f in zip(chord, _interp(n, s, d))]
    mid = s[-1]*.5
    t = _interp(p, s, mid+.35*step)-_interp(p, s, mid-.35*step)
    return (_interp(p, s, d), frames, step, _interp(p, s, mid),
            _band_frame(t, _interp(n, s, mid)), p)


def _leaf_drop(length, pos, tilt=0.):
    # Folded gold foil with a sharp midrib and a rounded shoulder.
    outline = length*np.array([[0., .03], [.19, -.21], [.25, -.42],
                               [.18, -.66], [0., -1.], [-.18, -.66],
                               [-.25, -.42], [-.19, -.21]])
    rings = []
    for scale, y in ((.93, 0.), (1., -.038), (.83, -.070)):
        q = (outline-[0., -.43*length])*scale+[0., -.43*length]
        rings.append(np.column_stack((q[:, 0], np.full(len(q), y*length), q[:, 1])))
    rings.append(np.array([[0., -.154*length, -.39*length]]))
    return _place(_loft(rings, "gold", "leaf"), pos, _roty(tilt))


def _crescent(r, pos):
    a = np.linspace(-2.21, 2.21, 21)
    t = np.linspace(0., np.pi, len(a))
    line = np.column_stack((r*np.sin(a), np.zeros(len(a)), -r*np.cos(a)))
    shape = _outline(8)
    inward = np.column_stack((-np.sin(a), np.zeros(len(a)), np.cos(a)))
    thickness = r*(.028+.245*np.sin(t)**1.22)
    # The path runs left to right at its lowest point.
    rings = (line[:, None] + inward[:, None]*shape[None, :, :1]*thickness[:, None, None]
             + np.array([0., -1., 0.])*shape[None, :, 1:]*
             (.46*thickness[:, None, None]))
    return _place(_loft(rings, "gold", "crescent"), pos)


def _forehead_medallion(r):
    parts = [_face_lathe([(0., 0.), (.93*r, 0.), (r, .055*r), (.98*r, .12*r),
                          (.90*r, .162*r), (.79*r, .112*r), (0., .137*r)],
                         28, "gold_dark"),
             _face_ring(.887*r, .032*r, (0., -.151*r, 0.), segments=24),
             _crescent(.52*r, (0., -.187*r, -.050*r)),
             _stone(.171*r, .116*r, .171*r, (0., -.178*r, .137*r), "ruby"),
             granulation(_circle(.739*r, -.140*r, 16), .044*r)]
    for i in range(-2, 3):
        x = i*.306*r
        z = -np.sqrt(r*r-x*x)
        parts.append(_face_ring(.079*r, .020*r, (x, -.069*r, z-.050*r),
                                segments=8, sides=4))
        parts.append(_leaf_drop((.50-.054*abs(i))*r,
                                (x, -.070*r, z-.108*r), -.075*i))
    return _merge(parts, "forehead_medallion")


def sirbandi2(path, normals):
    """Hinged forehead band. The lower edge and the centre pendant follow gravity."""
    points, frames, step, mid, middle_frame, p = _sample_band(path, normals, .014)
    w = min(.0129, .91*step)
    h = .70*w
    outline = np.array([[-.50, -.31], [-.34, -.48], [0., -.58],
                        [.34, -.48], [.50, -.31], [.50, .30], [.37, .47],
                        [-.37, .47], [-.50, .30]])*[w, h]
    parts = [sweep(p, min(.00043, .033*w), sides=5, mat="gold_dark")]
    plate = bevelled_plate(outline, .10*h, inner_rings=())
    border = [(x*w, -.124*h, z*h) for x in (-.31, 0., .31) for z in (-.31, .32)]
    base = _merge([plate, granulation(border, .058*h),
                   _leaf_drop(.58*h, (0., -.045*h, -.48*h)),
                   _tube(.36*h, .102*h, .044*h, (.49*w, 0., 0.),
                         (0., 0., 1.), segments=6)], "hinged_plate")
    for i, (pos, frame) in enumerate(zip(points, frames)):
        parts.append(_place(base, pos, frame))
        if i % 2 == 0:
            parts.append(_place(_stone(.16*w, .09*h, .21*h, (0., -.13*h, 0.),
                                       "ruby", 8, 4), pos, frame))
    r = .017
    local = [_face_ring(.0020, .00046, (0., -.0006, -.54*h-.0014), segments=12),
             _place(_forehead_medallion(r), (0., -.0007, -.54*h-.0030-r))]
    parts.append(_place(_merge(local, "pendant"), mid, middle_frame))
    return _merge(parts, "sirbandi2")


def parting_chain(path, normals):
    """Small overlapping gold plaques for the centre parting of the hair."""
    pts, frames, step, _, _, p = _sample_band(path, normals, .010)
    w = min(.0098, .99*step)
    outline = np.array([[-.54, 0.], [-.26, -.27], [.19, -.29], [.54, 0.],
                        [.19, .29], [-.26, .27]])*w
    plaque = bevelled_plate(outline, .075*w)
    setting = _stone(.142*w, .071*w, .109*w, (0., -.092*w, 0.), "gold", 8, 4)
    unit = _merge([plaque, setting,
                   granulation([(-.30*w, -.080*w, 0.), (.32*w, -.080*w, 0.)],
                               .051*w)], "parting_plate")
    return _merge([sweep(p, w*.058, sides=5, mat="gold_dark"),
                   *[_place(unit, pt, frame) for pt, frame in zip(pts, frames)]],
                  "parting_chain")


def ghau2(w=.07):
    """Deep gold amulet case with a turquoise lotus and twin suspension tubes."""
    _positive(w)
    r = w*.5
    outline = _outline(16, r, np.pi*.5, np.cos(np.pi/4)/np.cos(np.pi/8))
    parts = [bevelled_plate(outline, .37*r, "gold_dark", (.958, .927)),
             _place(bevelled_plate(.955*outline, .070*r, "gold", (.92, .855)),
                    (0., -.373*r, 0.))]
    for d in (.067, .29):
        edge = np.column_stack((outline[:, 0]*.994, np.full(16, -d*r),
                                outline[:, 1]*.994))
        parts.append(sweep(edge, .021*r, True, sides=6))
    face = -.448*r
    parts.append(_face_ring(.614*r, .023*r, (0., face, 0.), segments=32))
    for angle in _angles(8):
        b = _roty(angle)
        foot = np.array([0., face-.014*r, .107*r])
        setting = petal(.497*r, .130*r, .052*r, "gold_dark")
        jade = petal(.445*r, .108*r, .086*r, "turquoise")
        local = [_place(setting, foot), _place(jade, foot+[0., -.027*r, .020*r])]
        # Paired inward curls fill each point of the star.
        for sign in (-1, 1):
            a = np.linspace(-.46*np.pi, 1.63*np.pi, 14)
            rr = np.linspace(.104, .022, len(a))
            curve = np.column_stack((sign*r*(.077+rr*np.cos(a)),
                                     np.full(len(a), face-.008*r),
                                     r*(.741+rr*np.sin(a))))
            local.append(sweep(curve, .014*r, sides=5))
        local.append(_stone(.032*r, .021*r, .045*r, (0., face, .890*r),
                            "gold", 6, 3))
        parts.append(_place(_merge(local, "lotus_sector"), basis=b))
    parts += [_face_ring(.181*r, .030*r, (0., face-.058*r, 0.), segments=18),
              _stone(.163*r, .116*r, .163*r, (0., face-.070*r, 0.), "coral", 16, 6)]
    for sign in (-1, 1):
        x = sign*.256*r
        parts.append(_stone(.105*r, .087*r, .159*r, (x, -.164*r, .80*r),
                            "gold_dark", 10, 5))
        parts.append(_tube(.35*r, .097*r, .060*r, (x, -.165*r, .927*r),
                           (1., 0., 0.), segments=16))
    return _place(_merge(parts, "ghau2"), (0., 0., -1.024*r))


def garland(path, normals, radius=.006):
    """Overlapping red cloth tufts. Each short fluted cup faces outwards."""
    _positive(radius)
    pts, frames, step, _, _, _ = _sample_band(path, normals, 1.34*radius)
    a = _angles(10)
    lobes = np.where(np.arange(10) % 2, .78, 1.)
    rings = [np.array([[0., .24*radius, 0.]])]
    for size, depth in ((.61, -.10), (1., .12), (.92, .37), (.39, .20)):
        rr = radius*size*lobes
        rings.append(np.column_stack((rr*np.cos(a), -radius*(depth+.17*size*lobes),
                                      rr*np.sin(a))))
    rings.append(np.array([[0., -.41*radius, 0.]]))
    tuft = _loft(rings, "thread_red", "tuft")
    parts = []
    for i, (point, frame) in enumerate(zip(pts, frames)):
        phase = (i*2.39996323) % (2*np.pi)
        pos = point + frame[:, 2]*(.12*min(step, radius)*np.sin(phase))
        parts.append(_place(tuft, pos, frame @ _roty(phase)))
    return _merge(parts, "garland")


def _cloth_petal(length, width, curl):
    # Closed transverse sections give the cloth a turned lip and a thin back.
    rings = [np.array([[0., 0., 0.]])]
    a = _angles(12)
    for t, breadth in ((.15, .16), (.36, .49), (.61, .86), (.82, 1.),
                       (.94, .83), (.985, .48)):
        x = width*breadth*np.cos(a)
        fold = .37*np.cos(a)**2 + .13*np.cos(3*a)*breadth
        y = length*(-.23*t+.19*t*t+curl*t**4+.16*breadth*fold)
        y += length*.038*breadth*np.sin(a)
        z = length*(t-.072*breadth*np.cos(a)**2)
        rings.append(np.column_stack((x, y, z)))
    rings.append(np.array([[0., length*(-.040+curl), length]]))
    return _loft(rings, "thread_red", "cloth_petal")


def hair_flowers():
    """Three five-lobed red cloth blossoms with projecting gold stamens."""
    parts = []
    for x, z, size, phase in ((-.018, .003, .0180, .38),
                              (.018, .004, .0175, -.25),
                              (.001, -.013, .0158, .16)):
        petals = []
        for i, a in enumerate(_angles(5)+phase):
            length = size*(.96+.05*np.sin(2*a))
            mesh = _cloth_petal(length, .53*size, -.105-.038*(i % 3))
            petals.append(_place(mesh, (.055*size*np.sin(a), -.0008,
                                        .055*size*np.cos(a)), _roty(a)))
        petals.append(_stone(.21*size, .13*size, .20*size, (0., -.0022, 0.),
                             "gold_dark", 10, 5))
        for j, a in enumerate(_angles(7)):
            tip = np.array([.16*size*np.cos(a), -size*(.30+.04*(j % 2)),
                            size*(.16*np.sin(a)+.055)])
            root = np.array([tip[0]*.39, -.0019, tip[2]*.39])
            petals.append(sweep([root, tip], size*.024, sides=5))
            petals.append(_stone(.052*size, .049*size, .056*size, tip, "gold", 6, 3))
        parts.append(_place(_merge(petals, "flower"), (x, -.0006*(z < 0.), z)))
    cluster = _merge(parts, "hair_flowers")
    v = np.concatenate([m["verts"] for m in cluster])
    low, high = v.min(0), v.max(0)
    center = np.array([.5*(low[0]+high[0]), high[1], .5*(low[2]+high[2])])
    scale = .070/(high[0]-low[0])
    return [dict(m, verts=(m["verts"]-center)*scale) for m in cluster]


if __name__ == "__main__":
    a = np.linspace(-1.02, 1.02, 35)
    brow = np.column_stack((.083*np.sin(a), -.082*np.cos(a),
                            .010*(1.-np.cos(a))))
    brow_normals = _unit(np.column_stack((np.sin(a), -np.cos(a), .12*np.ones(len(a)))))
    b = np.linspace(.12, 1.64, 25)
    part = np.column_stack((np.zeros(len(b)), -.085*np.cos(b), .094*np.sin(b)))
    part_normals = _unit(np.column_stack((np.zeros(len(b)), -np.cos(b), np.sin(b))))
    cases = [
        ("tayo2", tayo2, 9000),
        ("lunswan2", lunswan2, 5000),
        ("earring_drop", earring_drop, 2500),
        ("madwari", madwari, 2500),
        ("sirbandi2", lambda: sirbandi2(brow, brow_normals), 10000),
        ("parting_chain", lambda: parting_chain(part, part_normals), None),
        ("ghau2", ghau2, 9000),
        ("garland", lambda: garland(brow, brow_normals), None),
        ("hair_flowers", hair_flowers, None),
    ]
    for name, build, limit in cases:
        meshes = build()
        count, low, high = _check(meshes, limit)
        if name == "hair_flowers":
            assert np.isclose(high[0]-low[0], .070)
            assert np.isclose(high[1], 0.)
        print(f"{name:16s} {count:6d} triangles  min {low}  max {high}")
