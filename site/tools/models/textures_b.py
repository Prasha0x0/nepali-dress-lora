"""Procedural dress materials. All lengths in tile_m are metres.

Image row 0 is v=1 (top). For a strip, v=1 is the hem edge and is the
first image row. Warp runs along v. Normals use OpenGL tangent space.
The apron is a complete panel assembly. Beads and ribbon wrap along u.
All other materials wrap along both axes.

Size sets the longest raster dimension. Native sizes are 2432 for the
apron (2048 pixels wide), 256 for beads, 1024 for hair and metalwork,
and 2048 for the other cloth. Charts are sampled once per yarn crossing.
The ornaments are original interpretations of traditional motif families.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


TAU = 2.0 * np.pi
BEADS = {"coral", "turquoise", "amber", "dzi"}
SILKS = {
    "silk_blouse_pink": (168, 88, 109),
    "silk_blouse_cream": (212, 197, 162),
    "silk_blouse_turq": (49, 134, 132),
}
METRES = {
    "pangden": (.66, .78),
    "brocade_maroon": (.24, .28),
    "brocade_navy": (.24, .28),
    "brocade_gold": (.12, .12),
    "wool_black": (.06, .06),
    **{name: (.16, .16) for name in SILKS},
    "bakkhu_trim": (.12, .04),
    "coral": (.024, .024),
    "turquoise": (.024, .024),
    "amber": (.024, .024),
    "dzi": (.028, .028),
    "repousse_gold": (.05, .05),
    "hair": (.08, .08),
}


def _dims(name, size):
    size = int(size)
    if size < 1:
        raise ValueError("size must be positive")
    a, b = METRES[name]
    ratio = 2048 / 2432 if name == "pangden" else a / b
    if ratio <= 1:
        return max(1, round(size * ratio)), size
    return size, max(1, round(size / ratio))


def _axis(n):
    return (np.arange(n, dtype=np.float32) + .5) / n


def _unit(a):
    return np.clip(a, 0, 1).astype(np.float32, copy=False)


def _byte(a):
    return np.clip(a + .5, 0, 255).astype(np.uint8)


def _rgb(base, light):
    return _byte(np.asarray(base, np.float32) * light[..., None])


def _package(name, rgb, height, mm, rough, metal=None):
    return dict(color=rgb, height=_unit(height), height_mm=float(mm),
                rough=_unit(rough), metal=None if metal is None else _unit(metal),
                tile_m=list(METRES[name]))


# The drawing plane is a square from -1 to 1 on both axes.
def _points(points):
    return np.rint((np.asarray(points) + 1) * 127.5).astype(np.int32)


def _line(img, points, ink, width=3, close=False):
    cv2.polylines(img, [_points(points)], close, int(ink), width, cv2.LINE_8)


def _fill(img, points, ink):
    cv2.fillPoly(img, [_points(points)], int(ink))


def _circle(img, x, y, r, ink, width=-1):
    cv2.circle(img, tuple(_points((x, y))), max(1, round(r * 127.5)),
               int(ink), width, cv2.LINE_8)


def _curve(points):
    """Sample joined cubic curves. Each new span adds three points."""
    p = np.asarray(points, np.float32)
    t = np.linspace(0, 1, 25, dtype=np.float32)[:, None]
    s = 1 - t
    return np.concatenate([
        s**3*p[i] + 3*s*s*t*p[i+1] + 3*s*t*t*p[i+2] + t**3*p[i+3]
        for i in range(0, len(p)-1, 3)
    ])


def _flower(small=False):
    im = np.zeros((256, 256), np.uint8)
    for r, w, ink in ((.94, 4, 1), (.89, 3, 2), (.83, 3, 1)):
        _circle(im, 0, 0, r, ink, w)
    for i in range(24):
        a = i * TAU / 24
        _circle(im, .888*np.cos(a), .888*np.sin(a), .025, 1)
    for count, reach, spread, offset, fill in (
        (8 if small else 12, .81, .19 if small else .155, 0, 2),
        (8, .61, .17, np.pi/8, 3),
    ):
        petal = _curve([(0, .1), (-spread, .28), (-spread, reach*.82),
                        (0, reach), (spread, reach*.82), (spread, .28), (0, .1)])
        for i in range(count):
            a = offset + TAU*i/count
            rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            p = petal @ rot
            _fill(im, p, fill)
            _line(im, p, 1, 4, True)
            _line(im, np.array([[0, .24], [0, reach*.78]]) @ rot, 1, 3)
    _circle(im, 0, 0, .215, 1)
    _circle(im, 0, 0, .165, 2)
    for i in range(6):
        a = i*TAU/6
        _circle(im, .097*np.cos(a), .097*np.sin(a), .027, 1)
    _circle(im, 0, 0, .034, 1)
    return im


def _cloud():
    im = np.zeros((256, 256), np.uint8)
    path = _curve([
        (-.94, .41), (-.68, .34), (-.57, -.02), (-.35, -.04),
        (-.53, -.32), (-.18, -.51), (-.05, -.31),
        (-.04, -.75), (.52, -.73), (.48, -.32),
        (.82, -.55), (1, -.1), (.68, .02),
        (.53, .08), (.42, -.03), (.46, -.16),
        (.18, -.05), (.15, .31), (-.14, .23),
        (-.47, .17), (-.63, .45), (-.94, .41)])
    _fill(im, path, 2)
    _line(im, path, 1, 6, True)
    _line(im, _curve([(-.68, .29), (-.38, .01), (-.18, .16), (.01, .01),
                      (.23, -.17), (.04, -.42), (.25, -.45),
                      (.41, -.47), (.37, -.26), (.25, -.30)]), 1, 5)
    return im


def _knot():
    # Trace one closed ribbon. Alternate its level at each crossing.
    im = np.zeros((256, 256), np.uint8)
    p = np.array([(0, 1), (3, 1), (3, 4), (2, 4), (2, 0), (1, 0),
                  (1, 3), (4, 3), (4, 2), (0, 2), (0, 1)], float)
    rot = .217 * np.array([[1, 1], [-1, 1]])
    path = (p-2) @ rot
    for width, ink in ((17, 1), (9, 3)):
        _line(im, path[:-1], ink, width, True)
    visits = []
    for i, (a, b) in enumerate(zip(p[:-1], p[1:])):
        for j in range(i+1, len(p)-1):
            c, d = p[j:j+2]
            horiz = a[1] == b[1]
            if horiz == (c[1] == d[1]):
                continue
            q = np.array([c[0], a[1]] if horiz else [a[0], c[1]])
            s = np.dot(q-a, b-a)/np.dot(b-a, b-a)
            t = np.dot(q-c, d-c)/np.dot(d-c, d-c)
            if 0 < s < 1 and 0 < t < 1:
                visits.extend([(i+s, i, q), (j+t, j, q)])
    for _, i, q in sorted(visits, key=lambda v: v[0])[::2]:
        direction = np.sign(p[i+1]-p[i])*.39
        bridge = (np.stack((q-direction, q+direction))-2) @ rot
        for width, ink in ((25, 0), (17, 1), (9, 3)):
            _line(im, bridge, ink, width)
    return im


def _stamp(stamp, x, y, rx, ry):
    ix = np.clip(((x/rx + 1)*128).astype(np.int32), 0, 255)
    iy = np.clip(((y/ry + 1)*128).astype(np.int32), 0, 255)
    return np.where((np.abs(x)<rx) & (np.abs(y)<ry), stamp[iy, ix], 0)


def _charts(name, nx, ny):
    x = _axis(nx)[None, :]
    y = _axis(ny)[:, None]
    if name.startswith("brocade"):
        # Two staggered columns close one rectangular half-drop repeat.
        col = np.floor(x*2)
        dx = (x*2 % 1)-.5
        dy = (y*2 + col*.5) % 1 - .5
        navy = name == "brocade_navy"
        chart = _stamp(_knot() if navy else _flower(name == "brocade_gold"),
                       dx, dy, .49, .43)
        cloud = _stamp(_cloud(), dx, (dy+1) % 1 - .5, .42, .15)
        return np.where(chart, chart, cloud).astype(np.uint8)
    if name in SILKS:
        col = np.floor(x*6)
        dx = (x*6 % 1)-.5
        dy = (y*6 + col*.5) % 1 - .5
        sprig = _stamp(_flower(True), dx, dy, .34, .34)
        return (sprig == 1).astype(np.uint8)
    if name == "bakkhu_trim":
        # The outer guards belong to the edge at row zero.
        bands = np.array([1, 3, 0, 2, 1, 0, 3, 2, 0, 1, 2, 0], np.uint8)
        chart = np.broadcast_to(bands[(y*24).astype(int) % len(bands)],
                                (ny, nx)).copy()
        dx = np.abs((x*8 % 1)-.5)
        d = dx + np.abs(y-.53)*2.5
        ribbon = np.where(d < .17, 2, np.where(d < .29, 0,
                          np.where(d < .39, 1, np.where(d < .52, 3, 0))))
        return np.where(np.abs(y-.53)<.22, ribbon, chart).astype(np.uint8)
    return np.zeros((ny, nx), np.uint8)


def _apron_yarns(ny, panel, rng):
    # Each entry is one narrow stripe. The numbers set relative pick counts.
    groups = [
        [(48, 33, 46), (115, 48, 69), (172, 72, 87), (201, 120, 135)],
        [(82, 39, 49), (152, 56, 48), (192, 97, 52), (212, 153, 72)],
        [(69, 59, 37), (133, 114, 49), (186, 158, 71), (210, 190, 126)],
        [(32, 59, 54), (46, 89, 66), (73, 118, 77), (128, 151, 103)],
        [(36, 45, 62), (41, 70, 92), (56, 103, 129), (109, 150, 166)],
        [(53, 38, 60), (86, 59, 97), (133, 91, 123), (170, 127, 148)],
        [(36, 33, 40), (86, 79, 86), (163, 152, 145), (217, 205, 185)],
    ]
    period = (.103, .109, .098)[panel]
    picks = (np.arange(ny)+.5)*.78/ny + (.012, .049, .077)[panel]
    phase = picks/period
    widths = np.array([3, 5, 6, 3, 2, 3], float)
    edges = np.cumsum(widths)/widths.sum()
    group = (phase*7).astype(int) % 7
    slot = np.searchsorted(edges, phase*7 % 1)
    index = np.array([0, 1, 2, 3, 1, 0])[slot]
    c = np.array(groups, np.float32)[group, index]
    batches = rng.uniform(.94, 1.06, (12, 7, 1))
    return (c*batches[phase.astype(int), group]).astype(np.float32)


def _thread_count(length, pitch, repeat):
    return max(repeat, repeat*round(length/(pitch*repeat)))


def _cloth(name, size, seed):
    w, h = _dims(name, size)
    apron = name == "pangden"
    wool = apron or name == "wool_black"
    brocade = name.startswith("brocade")
    trim = name == "bakkhu_trim"
    figured = brocade or trim
    pink_family = name in SILKS
    panels = 3 if apron else 1
    # Keep complete twill and satin drafts at the tile boundaries.
    repeat = 4 if wool or trim else 8
    mx, my = METRES[name]
    nx = _thread_count(mx/panels, .00066 if wool else .00052, repeat)
    ny = _thread_count(my, .00072 if wool else .00055, repeat)
    chart = _charts(name, nx, ny)
    bases = {"pangden": (56, 46, 54), "wool_black": (42, 40, 42),
             "brocade_maroon": (92, 29, 49), "brocade_navy": (31, 42, 66),
             "brocade_gold": (163, 123, 60), "bakkhu_trim": (80, 41, 50),
             **SILKS}
    base = np.array(bases[name], np.float32)
    palette = np.array({
        "brocade_maroon": [base, (200, 164, 91), (74, 125, 104), (144, 91, 58)],
        "brocade_navy": [base, (183, 153, 96), (86, 110, 114), (128, 99, 59)],
        "brocade_gold": [base, (224, 191, 117), (121, 82, 46), (165, 127, 65)],
        "bakkhu_trim": [base, (195, 153, 78), (66, 125, 117), (147, 53, 60)]
    }.get(name, [base]*4), np.float32)
    color = np.empty((h, w, 3), np.uint8)
    height = np.empty((h, w), np.float32)
    rough = np.empty_like(height)
    metal = np.empty_like(height) if brocade else None
    rng = np.random.default_rng(seed)
    for panel in range(panels):
        left, right = round(w*panel/panels), round(w*(panel+1)/panels)
        if left == right:
            continue
        u = _axis(right-left)[None, :]
        wy = _apron_yarns(ny, panel, rng) if apron else np.tile(base, (ny, 1))
        wy *= rng.uniform(.92, 1.07, (ny, 1))
        wx = (base*rng.uniform(.89, 1.08, (nx, 1))
              * rng.uniform(.975, 1.025, (nx, 3))).astype(np.float32)
        if apron:
            wx *= .88
        wy = wy.astype(np.float32)
        # Independent yarn diameter, crown height and slub phase.
        def yarns(n):
            return tuple(rng.uniform(lo, hi, n).astype(np.float32)
                         for lo, hi in ((.86, 1.14), (.92, 1.08), (0, TAU)))
        width_x, lift_x, phase_x = yarns(nx)
        width_y, lift_y, phase_y = yarns(ny)
        phases = rng.uniform(0, TAU, 6)
        for row in range(0, h, 96):
            end = min(row+96, h)
            v = ((np.arange(row, end, dtype=np.float32)+.5)/h)[:, None]
            a = u*nx + .095*np.sin(TAU*(v*3+u)+phases[0]) + .035*np.sin(TAU*v*13)
            b = v*ny + .09*np.sin(TAU*(u*3-v)+phases[1]) + .04*np.sin(TAU*u*9)
            ai, bi = np.floor(a).astype(np.int32), np.floor(b).astype(np.int32)
            i, j = ai % nx, bi % ny
            dx, dy = a-ai-.5, b-bi-.5
            dx, dy = dx.astype(np.float32), dy.astype(np.float32)
            sx = np.maximum(0, np.cos(TAU*v*7+phase_x[i]))**12
            sy = np.maximum(0, np.cos(TAU*u*5+phase_y[j]))**12
            cx = np.maximum(0, 1-(1.94*dx/(width_x[i]+.13*sx))**2)**.65
            cy = np.maximum(0, 1-(1.94*dy/(width_y[j]+.16*sy))**2)**.65
            motif = chart[j, i]
            if wool or trim:
                warp_up = ((i-j) % 4) < (1 if apron else 2)
            else:
                warp_up = ((i-3*j) % 8) != 0
                if pink_family:
                    warp_up ^= motif.astype(bool)
            shift = np.where(warp_up, .19, -.19).astype(np.float32)
            hx = .08 + cx*(.36*lift_x[i]+.046*sx+shift*cy)
            hy = .08 + cy*(.36*lift_y[j]+.052*sy-shift*cx)
            warp = _unit(.5+(hx-hy)*6)
            surface = np.maximum(hx, hy)
            mix = wy[j] + warp[..., None]*(wx[i]-wy[j])
            # A binding warp catches each long supplementary float.
            coverage = np.zeros_like(surface)
            if figured:
                binding = ((i-3*j) % 8) == 0
                extra = .22 + cy*(.58+.06*sy) - .45*binding*cx
                coverage = _unit((extra-surface)*10+.4)*(motif != 0)
                surface += np.maximum(extra-surface, 0)*(motif != 0)
                mix += coverage[..., None]*(palette[motif]*
                       (lift_y[j]*.45+.55)[..., None]-mix)
            # Fine twisted plies follow the visible direction.
            visible_warp = warp*(1-coverage)
            ply = (visible_warp*np.sin(TAU*(a*2+b*.25)+phases[2]) +
                   (1-visible_warp)*np.sin(TAU*(b*2-a*.25)+phases[3]))
            # Fade ply detail when the output cannot resolve it.
            ply *= min(1., (right-left)/nx/5, h/ny/5)
            dye = (.026*np.cos(TAU*(2*u+v)+phases[4])
                   + .018*np.cos(TAU*(u-3*v)+phases[5]))
            surface += (.021 if wool else .014)*ply
            shade = .84+.29*surface+dye+.039*ply
            if pink_family:
                shade += .055*motif
            if apron:
                dist = np.full_like(u, 1.)
                if panel:
                    dist = np.minimum(dist, u*mx/3)
                if panel < 2:
                    dist = np.minimum(dist, (1-u)*mx/3)
                fold = np.exp(-((dist-.00125)/.00070)**2)
                groove = np.exp(-(dist/.00062)**2)
                stitch = groove*np.maximum(0, np.cos(TAU*(v*260+panel*.17)))**4
                surface += .12*fold-.23*groove+.16*stitch
                shade += .04*fold-.23*groove+.10*stitch
            sl = np.s_[row:end, left:right]
            color[sl] = _rgb(mix, shade)
            height[sl] = _unit(surface)
            r0 = .87 if wool else (.59 if trim else .48)
            rough[sl] = _unit(r0+.045*ply+.05*(1-surface)-.03*visible_warp)
            if brocade:
                gold = coverage*((motif == 1) | ((motif == 3) & (name != "brocade_maroon")))
                ground = .28*(1-coverage) if name == "brocade_gold" else 0.
                metal[sl] = _unit(.61*gold+ground)
                rough[sl] = _unit(rough[sl]-.16*gold-.16*ground)
    return _package(name, color, height, .85 if apron else (.62 if wool else .46),
                    rough, metal)


def pangden(size=2432, seed=7):
    return _cloth("pangden", size, seed)


def brocade_maroon(size=2048, seed=7):
    return _cloth("brocade_maroon", size, seed)


def brocade_navy(size=2048, seed=7):
    return _cloth("brocade_navy", size, seed)


def brocade_gold(size=2048, seed=7):
    return _cloth("brocade_gold", size, seed)


def wool_black(size=2048, seed=7):
    return _cloth("wool_black", size, seed)


def silk_blouse_pink(size=2048, seed=7):
    return _cloth("silk_blouse_pink", size, seed)


def silk_blouse_cream(size=2048, seed=7):
    return _cloth("silk_blouse_cream", size, seed)


def silk_blouse_turq(size=2048, seed=7):
    return _cloth("silk_blouse_turq", size, seed)


def bakkhu_trim(size=2048, seed=7):
    return _cloth("bakkhu_trim", size, seed)


def _noise(x, y, nx, ny, rng):
    # Smooth value noise on a periodic lattice.
    grid = rng.uniform(-1, 1, (ny, nx)).astype(np.float32)
    a, b = x*nx, y*ny
    i, j = np.floor(a).astype(np.int32), np.floor(b).astype(np.int32)
    f, g = (a-i).astype(np.float32), (b-j).astype(np.float32)
    f, g = f*f*(3-2*f), g*g*(3-2*g)
    i, j = i % nx, j % ny
    k, l = (i+1) % nx, (j+1) % ny
    return ((1-g)*((1-f)*grid[j, i]+f*grid[j, k])
            + g*((1-f)*grid[l, i]+f*grid[l, k]))


def _matrix(x, y, rng):
    # The gap between neighbouring cell distances outlines the matrix.
    sx, sy = 6, 5
    points = rng.uniform(.12, .88, (sy, sx, 2)).astype(np.float32)
    a, b = x*sx, y*sy
    i, j = np.floor(a).astype(np.int32), np.floor(b).astype(np.int32)
    first = np.full(np.broadcast_shapes(a.shape, b.shape), np.inf, np.float32)
    second = first.copy()
    for v in range(-1, 2):
        for u in range(-1, 2):
            centers = points[(j+v) % sy, (i+u) % sx]
            d = ((i+u-a+centers[..., 0])**2 +
                 (j+v-b+centers[..., 1])**2).astype(np.float32)
            second = np.minimum(second, np.maximum(first, d))
            first = np.minimum(first, d)
    return np.sqrt(second)-np.sqrt(first)


def _stone(name, size, seed):
    w, h = _dims(name, size)
    u, v = _axis(w)[None, :], _axis(h)[:, None]
    rng = np.random.default_rng(seed)
    low = _noise(u, v, 5, 4, rng)
    grain = _noise(u, v, 58, 63, rng)
    haze = .73*low+.27*_noise(u, v, 13, 14, rng)
    phase = rng.random()
    if name == "coral":
        line = (.5+.5*np.cos(TAU*(v*27+1.2*np.sin(TAU*(u+phase))
                                  +.61*low)))**9
        pores = np.maximum(grain-.56, 0)
        light = 1+.082*haze-.073*line-.17*pores
        color = _rgb((181, 76, 58), light)
        ht, rough, mm = .52-.21*line-.38*pores+.11*haze, .39+.08*line, .05
    elif name == "turquoise":
        gap = _matrix(u+.029*low+.008*grain,
                      v+.045*_noise(u, v, 6, 6, rng), rng)
        vein = np.exp(-(gap/(.049+.016*low))**2)*_unit(.83+.57*haze+.25*grain)
        halo = np.exp(-(gap/.135)**2)
        base = np.array([62, 151, 144])*(1+.17*haze[..., None])
        base += halo[..., None]*[17, -12, -16]
        color = _rgb(base*(1-vein[..., None])+np.array([86, 66, 46])*vein[..., None],
                     1+.042*grain)
        ht, rough, mm = .52+.11*haze-.21*vein, .31+.19*vein+.04*grain, .065
    elif name == "amber":
        flow = _noise(u+.052*low, v+.12*low, 7, 15, rng)
        cloud = _unit(.43+.39*low+.56*flow)
        fleck = np.maximum(0, grain-.62)**2
        color = _byte(np.array([140, 69, 26])+cloud[..., None]*[83, 88, 43]
                      -fleck[..., None]*[91, 96, 49])
        ht, rough, mm = .49+.07*grain+.12*haze, .24+.07*cloud+.03*grain, .03
    else:
        x = u + .006*low
        y = v + .007*haze
        band = np.zeros_like(low)
        for center in (.095, .15, .85, .905):
            band = np.maximum(band, _unit((.012-np.abs(y-center))*230))
        for k in range(3):
            dx = (x-(k+.5)/3-phase+.5) % 1-.5
            dy = y-(.48+.065*np.cos(TAU*k/3))
            radius = np.sqrt((dx/.132)**2+(dy/.164)**2)
            eye = np.maximum(_unit((.112-np.abs(radius-.86))*12),
                             _unit((.30-radius)*14))
            band = np.maximum(band, eye)
        color = _rgb(np.array([53, 40, 35])+band[..., None]*[153, 151, 133],
                     1+.074*haze+.025*grain)
        ht, rough, mm = .47+.085*band+.11*haze, .34+.05*band+.041*grain, .04
    return _package(name, color, ht, mm, rough)


def coral(size=256, seed=7):
    return _stone("coral", size, seed)


def turquoise(size=256, seed=7):
    return _stone("turquoise", size, seed)


def amber(size=256, seed=7):
    return _stone("amber", size, seed)


def dzi(size=256, seed=7):
    return _stone("dzi", size, seed)


def _scroll_die():
    # A palmette grows between two turned stems. White is raised metal.
    im = np.zeros((256, 256), np.uint8)
    for sign in (-1, 1):
        mirror = np.array([sign, 1])
        path = _curve([(0, .94), (.02, .61), (.73, .54), (.84, .06),
                       (.99, -.52), (.42, -.77), (.34, -.35),
                       (.28, -.04), (.74, -.03), (.65, -.30),
                       (.62, -.42), (.47, -.40), (.49, -.28)])
        _line(im, path*mirror, 255, 11)
        for dx, dy, scale in ((.47, .49, .57), (.68, .29, .39),
                              (.14, .62, .55)):
            leaf = _curve([(0, 0), (.52, .06), (.61, -.32), (.70, -.47),
                           (.29, -.40), (.08, -.33), (0, 0)])
            p = (leaf*scale+[dx, dy])*mirror
            _fill(im, p, 255)
            vein = np.array([[.09, -.06], [.47, -.28]])*scale+[dx, dy]
            _line(im, vein*mirror, 0, 2)
        petal = _curve([(0, .49), (.03, .12), (.42, .04), (.34, -.16),
                        (.17, -.10), (.02, .02), (0, .24)])
        _fill(im, petal*mirror, 255)
    petal = _curve([(0, .23), (-.24, -.04), (-.14, -.31), (0, -.52),
                    (.14, -.31), (.24, -.04), (0, .23)])
    _fill(im, petal, 255)
    _line(im, [(0, .09), (0, -.32)], 0, 2)
    for k in range(9):
        x = (k-4)*.20
        _circle(im, x, -.85+.08*np.cos(x*np.pi), .047, 255)
    return im


def repousse_gold(size=1024, seed=7):
    w, h = _dims("repousse_gold", size)
    rng = np.random.default_rng(seed)
    u, v = _axis(w)[None, :], _axis(h)[:, None]
    die = _scroll_die()
    inside = cv2.distanceTransform(die, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(255-die, cv2.DIST_L2, 5)
    dome = 1-np.exp(-inside/5.5)
    chase = np.exp(-((outside-2.7)/1.65)**2)*(outside > 0)
    stamp = (.27+.67*dome-.12*chase).astype(np.float32)
    col = np.floor(u*2)
    x, y = np.broadcast_arrays((u*2 % 1)*256-.5, ((v*2+.5*col) % 1)*256-.5)
    relief = cv2.remap(stamp, np.ascontiguousarray(x, dtype=np.float32),
                       np.ascontiguousarray(y, dtype=np.float32),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    hammer = _noise(u, v, 38, 42, rng)
    grain = _noise(u, v, 173, 177, rng)
    field = _unit((.41-relief)*6)
    ht = relief + field*(.028*hammer+.013*grain)
    # Local occlusion catches chased lines next to the raised work.
    radius = max(1, round(w*.006))
    padded = np.pad(ht, radius, mode="wrap")
    blur = cv2.GaussianBlur(padded, (2*radius+1,)*2, max(.5, radius/2))
    ao = _unit(1-1.25*np.maximum(blur[radius:-radius, radius:-radius]-ht, 0))
    color = _rgb((198, 165, 106), .96+.04*hammer+.03*(1-field))
    result = _package("repousse_gold", color, ht, 1.15,
                      .31+.18*field+.045*grain, np.full_like(ht, .89))
    result["ao"] = ao
    return result


def hair(size=1024, seed=7):
    w, h = _dims("hair", size)
    rng = np.random.default_rng(seed)
    u, v = _axis(w)[None, :], _axis(h)[:, None]
    n = 384
    wander = (1.75*np.sin(TAU*(v+u*2))+.67*np.sin(TAU*(v*3-u))
              +.22*np.sin(TAU*(v*5+u*8)))
    a = n*u+wander
    index = np.floor(a).astype(np.int32)
    f = (a-index-.5).astype(np.float32)
    i = index % n
    width = rng.uniform(.83, 1.11, n).astype(np.float32)[i]
    core = np.maximum(0, 1-(2*f/width)**2)**.61
    tone = rng.uniform(.72, 1.26, n).astype(np.float32)[i]
    bundle = _noise(u, v, 37, 3, rng)
    light = (.73+.33*core+.13*bundle)*tone
    ht = .17+.49*core+.12*bundle+.065*tone
    return _package("hair", _rgb((39, 31, 29), light), ht, .115,
                    .49-.14*core+.043*bundle)


TEXTURES = {
    fn.__name__: fn for fn in (
        pangden, brocade_maroon, brocade_navy, brocade_gold, wool_black,
        silk_blouse_pink, silk_blouse_cream, silk_blouse_turq, bakkhu_trim,
        coral, turquoise, amber, dzi, repousse_gold, hair)
}


def _derivative(a, axis, wrap):
    n = a.shape[axis]
    if n == 1:
        return np.zeros_like(a)
    if wrap:
        return .5*(np.roll(a, -1, axis)-np.roll(a, 1, axis))
    return np.gradient(a, axis=axis)


def _normal(name, tex):
    a = tex["height"]
    h, w = a.shape
    mx, my = tex["tile_m"]
    metres = tex["height_mm"]*.001
    x = _derivative(a, 1, name != "pangden")*(-metres*w/mx)
    wrap_y = name not in BEADS and name not in ("pangden", "bakkhu_trim")
    y = _derivative(a, 0, wrap_y)*(metres*h/my)
    z = 1/np.sqrt(1+x*x+y*y)
    normal = np.empty((h, w, 3), np.uint8)
    for channel, value in enumerate((x*z, y*z, z)):
        normal[..., channel] = _byte(127.5*(1+value))
    return normal


def _png(path, data):
    Image.fromarray(data).save(path, compress_level=2)


def _sheet_tile(rgb, normal):
    h, w = rgb.shape[:2]
    side = 224
    scale = side/max(h, w)
    full = Image.fromarray(rgb).resize((max(1, round(w*scale)), max(1, round(h*scale))),
                                       Image.Resampling.LANCZOS)
    # Use the same fit scale for the overview and its threefold enlargement.
    span = max(1, round(side/(scale*3)))
    cw, ch = min(w, span), min(h, span)
    x, y = (w-cw)//2, (h-ch)//2
    # Show an apron join inside the detail.
    if abs(w/h-2048/2432) < .001 and w > cw:
        x = max(0, w//3-cw//2)
    crop = np.s_[y:y+ch, x:x+cw]
    n = normal[crop].astype(np.float32)/127.5-1
    diffuse = np.maximum(0, -.64*n[..., 0]+.47*n[..., 1]+.61*n[..., 2])
    lit = _rgb(rgb[crop], (.49+.78*diffuse)**.65)
    detail = Image.fromarray(lit).resize(
        (max(1, min(side, round(cw*scale*3))), max(1, min(side, round(ch*scale*3)))),
        Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (side*2+6, side), (41, 39, 38))
    tile.paste(full, ((side-full.width)//2, (side-full.height)//2))
    tile.paste(detail, (side+6+(side-detail.width)//2, (side-detail.height)//2))
    return tile


def _save(outdir, names, size, sheet):
    path = Path(outdir)
    path.mkdir(parents=True, exist_ok=True)
    selected = list(TEXTURES) if names is None else (
        [names] if isinstance(names, str) else list(names))
    unknown = set(selected)-TEXTURES.keys()
    if unknown:
        raise ValueError("Unknown textures: "+", ".join(sorted(unknown)))
    manifest = path/"textures.json"
    meta = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    tiles = []
    for name in selected:
        fn = TEXTURES[name]
        tex = fn() if size is None else fn(size=size)
        normal = _normal(name, tex)
        _png(path/f"{name}_color.png", tex["color"])
        _png(path/f"{name}_normal.png", normal)
        for key in ("rough", "metal", "ao"):
            if tex.get(key) is not None:
                _png(path/f"{name}_{key}.png", _byte(tex[key]*255))
        meta[name] = {"tile_m": tex["tile_m"], "height_mm": tex["height_mm"],
                      "wrap_u": name != "pangden",
                      "wrap_v": name not in BEADS | {"pangden", "bakkhu_trim"}}
        if sheet:
            tiles.append(_sheet_tile(tex["color"], normal))
        del tex, normal
    manifest.write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    if tiles:
        cols = min(3, len(tiles))
        rows = (len(tiles)+cols-1)//cols
        w, h = tiles[0].size
        contact = Image.new("RGB", ((w+8)*cols-8, (h+8)*rows-8), (26, 25, 24))
        for i, tile in enumerate(tiles):
            contact.paste(tile, ((i % cols)*(w+8), (i//cols)*(h+8)))
        target = Path(sheet)
        target.parent.mkdir(parents=True, exist_ok=True)
        contact.save(target, quality=93)


def save_all(outdir, names=None, size=None):
    _save(outdir, names, size, None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outdir")
    parser.add_argument("names", nargs="*")
    parser.add_argument("--size", type=int)
    parser.add_argument("--sheet")
    args = parser.parse_intermixed_args()
    _save(args.outdir, args.names or None, args.size, args.sheet)
