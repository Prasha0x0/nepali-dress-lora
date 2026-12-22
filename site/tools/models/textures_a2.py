"""Additional Nepali garment textiles. Dimensions are in metres.

Image row 0 is v=1 (top). For a strip, v=1 is the hem edge and is the
FIRST image row. Strips repeat along u. All other maps repeat on both axes.
Colour is sRGB. Height, roughness and metalness are linear data. Normals
use OpenGL tangent space. The warp runs along v and the weft along u.

The floral print is an original drawing. Its pigment follows the cotton
surface. Only woven floats and zari add relief above the ground weave.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from textures_a import _dimensions, _normals, _preview, _random_field, _yarn


# Each chart cell is one end by one pick.
_SPECS = {
    "haku_border": ((.16, .12), 240, 180, .48),
    "haku_blouse": ((.16, .16), 216, 216, .58),
    "gunyu_floral": ((.42, .42), 600, 600, .38),
    "patuka_yellow": ((.10, .10), 144, 144, .94),
    "patuka_red": ((.10, .10), 144, 144, .94),
    "gunyu_hem": ((.20, .06), 288, 84, .64),
}
_STRIPS = {"haku_border", "gunyu_hem"}
_TAU = 2*np.pi
_PRINT_RED = (208, 22, 32)


def _bezier(start, segments, samples=12):
    t = np.linspace(0., 1., samples+1)[1:, None]
    p = np.asarray(start, dtype=float)
    path = [p[None]]
    for a, b, end in segments:
        q = np.asarray(end, dtype=float)
        path.append((1-t)**3*p + 3*(1-t)**2*t*np.asarray(a)
                    + 3*(1-t)*t*t*np.asarray(b) + t**3*q)
        p = q
    return np.concatenate(path)


def _ink_chart(name, nx, ny):
    a = np.zeros((ny, nx), np.uint8)
    palette = [(0, 0, 0)]
    y, x = np.indices(a.shape)
    if name == "haku_blouse":
        palette += [(221, 211, 189), (181, 48, 42), (219, 119, 52),
                    (44, 76, 52)]
        # Nine pick bands. A shift distinguishes adjacent repeats at the join.
        for n in range(9):
            r = y - (12+24*n)
            u = (x + 5*n) % 24
            if n % 2 == 0:
                a[(r == -7) & ((u % 6) < 4)] = 4
                a[(np.abs(r+4) <= 1) & (((u-r) % 9) < 3)] = 1
                step = np.abs((u % 12)-6)//2
                a[(r == step+1) & ((u % 6) != 5)] = 2
                a[(r == step+2) & ((u % 6) != 5)] = 3
            else:
                a[(np.abs(r+5) < 2) & (((u+r) % 8) < 3)] = 1
                d = np.abs((u % 12)-6)
                ring = d + 2*np.abs(r-1)
                a[(ring >= 4) & (ring <= 6)] = 2
                a[(ring <= 2)] = 3
                a[(r == 7) & ((u % 6) < 4)] = 4
    elif name == "gunyu_hem":
        palette += [(194, 148, 62), (228, 188, 96)]
        a[5:7] = 1
        a[5] = 2
        a[-7:-5] = 1
        a[-6] = 2
        # A branch meets each bend in the continuous gold stem.
        p = x % 48
        mid = np.rint(42+9*np.sin(_TAU*p/48)).astype(int)
        a[np.abs(y-mid) <= 1] = 1
        a[y == mid-1] = 2
        for k in range(0, nx, 24):
            flip = 1 if k % 48 == 0 else -1
            def pts(coords):
                v = np.asarray(coords)
                return np.column_stack((k+v[:, 0], 42+flip*v[:, 1])).astype(np.int32)
            branch = _bezier((1, 1), [((5, 0), (7, -12), (18, -18))])
            cv2.polylines(a, [pts(branch)], False, 1, 2)
            leaf = _bezier((7, -7), [
                ((8, -16), (18, -20), (22, -19)),
                ((19, -12), (14, -6), (7, -7)),
            ])
            cv2.fillPoly(a, [pts(leaf)], 1)
            cv2.line(a, tuple(pts([(9, -9)])[0]), tuple(pts([(18, -16)])[0]), 2, 1)
            small = _bezier((6, -5), [
                ((1, -6), (1, -13), (2, -15)),
                ((7, -13), (9, -9), (6, -5)),
            ])
            cv2.fillPoly(a, [pts(small)], 2)
    return a, np.array(palette, np.float32)


# Print geometry is in mm until a path is painted into its sprite.
def _unit(angle):
    return np.array([np.cos(angle), np.sin(angle)])


def _side(axis):
    return np.array([-axis[1], axis[0]])


def _rgb(colour):
    return tuple(int(v) for v in colour)


class _Painting:
    def __init__(self, scale, extent):
        self.scale = scale
        self.c = int(np.ceil(scale*extent))+2
        self.image = np.empty((2*self.c+1, 2*self.c+1, 3), np.uint8)
        self.image[:] = _PRINT_RED

    def points(self, p):
        return np.rint(self.c + self.scale*np.asarray(p)).astype(np.int32)

    def line(self, p, colour, width):
        cv2.polylines(self.image, [self.points(p)], False, _rgb(colour),
                      max(1, round(width*self.scale)), cv2.LINE_8)

    def fill(self, p, colour):
        cv2.fillPoly(self.image, [self.points(p)], _rgb(colour))

    def dot(self, xy, radius, colour):
        cv2.circle(self.image, tuple(self.points(xy)),
                   max(1, round(radius*self.scale)), _rgb(colour), -1)


def _leaf(pic, root, axis, length, width, curl, light=False):
    side = _side(axis)
    t = np.linspace(0, 1, 49)
    spine = root + length*t[:, None]*axis + curl*np.sin(np.pi*t)[:, None]*side
    tooth = np.array([.85, .94, 1.06, 1.13])[np.arange(t.size) % 4]
    spread = width*(np.sin(np.pi*t)**.88)*tooth
    left = spine + spread[:, None]*side
    right = spine - .83*spread[:, None]*side
    pic.fill(np.concatenate([left, right[::-1]]), (24, 75, 55))
    pic.fill(np.concatenate([left, spine[::-1]]),
             (47, 146, 88) if light else (34, 122, 81))
    pic.fill(np.concatenate([spine, right[::-1]]),
             (31, 109, 72) if light else (23, 91, 70))
    pic.line(spine[1:-2], (151, 168, 87), .36)
    for i in (11, 21, 31):
        pic.line([left[i+7], spine[i], right[i+7]], (88, 144, 87), .24)


def _bud(pic, root, axis, length, colours):
    side = _side(axis)
    curve = _bezier((0, 0), [
        ((-.35, .20), (-.43, .76), (-.13, .94)),
        ((-.05, 1.06), (.04, .86), (.13, .96)),
        ((.47, .81), (.32, .29), (0, 0)),
    ])
    pic.fill(root+length*(curve[:, :1]*side+curve[:, 1:]*axis), colours[1])
    pic.line([root+.26*length*axis, root+.79*length*axis+.09*length*side],
             colours[2], .53)
    calyx = np.array([root-.9*axis, root+.37*length*axis-.22*length*side,
                      root+.21*length*axis, root+.44*length*axis+.19*length*side])
    pic.fill(calyx, (33, 106, 70))


# Petal pigments go from the throat through the body to the rim.
_BLUE = ((31, 36, 103), (46, 71, 178), (115, 155, 230))
_GOLD = ((174, 74, 23), (240, 170, 30), (255, 224, 112))
_CREAM = ((175, 133, 126), (239, 222, 201), (255, 246, 219))
_INDIGO = ((45, 31, 106), (72, 82, 179), (156, 167, 229))
_HONEY = ((185, 78, 34), (235, 142, 42), (252, 204, 91))

# Outer and inner petal whorls have separate proportions.
# Each entry gives count, radius fraction, half width and pigment.
_FLOWERS = (
    ((8, 1., .49, _BLUE), (6, .59, .47, _INDIGO)),          # Anemone
    ((14, 1., .263, _CREAM), (11, .75, .26, _CREAM)),      # Daisy
    ((12, 1., .35, _HONEY), (10, .77, .36, _GOLD),
     (8, .52, .38, _GOLD)),                                 # Marigold
    ((10, 1., .38, _INDIGO), (8, .67, .39, _BLUE)),         # Cornflower
    ((5, 1., .76, _CREAM), (5, .68, .65, _CREAM)),         # Wild rose
    ((8, 1., .46, _GOLD), (7, .64, .44, _HONEY)),           # Cosmos
)


def _petal_path(species):
    if species == 3:
        tip = [((-.95, .84), (-.74, .91), (-.73, 1.0)),
               ((-.53, .96), (-.48, .91), (-.38, .88)),
               ((-.18, .95), (-.13, 1.), (0, 1.05)),
               ((.14, .99), (.24, .94), (.35, .87)),
               ((.49, .93), (.58, .96), (.66, .99)),
               ((.73, .90), (.93, .82), (.95, .73))]
    elif species in (2, 4, 5):
        tip = [((-1.08, .89), (-.75, 1.05), (-.39, 1.0)),
               ((-.17, .98), (-.12, .93), (0, .93)),
               ((.18, .96), (.32, 1.04), (.56, 1.0)),
               ((.84, .98), (1.03, .87), (.95, .73))]
    else:
        tip = [((-.99, .90), (-.57, 1.03), (-.08, 1.02)),
               ((.47, 1.04), (.93, .92), (.95, .73))]
    return _bezier((-.10, .075), [
        ((-.40, .21), (-1.01, .48), (-.96, .73)),
        *tip, ((.93, .50), (.35, .21), (.13, .09)),
        ((.04, .04), (-.04, .05), (-.10, .075)),
    ])


_PATHS = tuple(_petal_path(i) for i in range(len(_FLOWERS)))


def _petal(pic, species, axis, length, width, bend, pigments, wash):
    side = _side(axis)
    def position(uv):
        u, v = uv[:, :1], uv[:, 1:]
        return axis*(v*length) + side*(u*width + bend*v*v)

    outline = position(_PATHS[species])
    poly = pic.points(outline)
    x, y, w, h = cv2.boundingRect(poly)
    # The sprite margin contains the entire outline.
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [poly-np.array([x, y], np.int32)], 255)
    px = (np.arange(x, x+w, dtype=np.float32)[None, :]-pic.c)/pic.scale
    py = (np.arange(y, y+h, dtype=np.float32)[:, None]-pic.c)/pic.scale
    v = ((px*float(axis[0])+py*float(axis[1]))/length).astype(np.float32)
    u = ((px*float(side[0])+py*float(side[1])-bend*v*v)/width).astype(np.float32)
    # A pale fold sits to one side of the petal centre.
    tone = np.clip(.03+.80*v+.16*np.exp(-5*(u+.23)**2)-.075*u*u+wash, 0, 1)
    dark, body, rim = np.asarray(pigments, np.float32)
    f = np.minimum(1, tone*1.72)[..., None]
    g = np.maximum(0, (tone-.58)/.42)[..., None]
    paint = (dark+(body-dark)*f+(rim-body)*g).clip(0, 255).astype(np.uint8)
    cv2.copyTo(paint, mask, pic.image[y:y+h, x:x+w])
    edge = .70*body+.30*dark if species not in (0, 3) else .49*body+.51*rim
    pic.line(outline, edge, .40)
    vein = .57*body+.43*dark
    for end, stop in [(-.54, .78), (-.05, .87), (.49, .77)]:
        stroke = _bezier((.035, .21), [
            ((end*.22, .38), (end*.90, .55), (end, stop)),
        ])
        pic.line(position(stroke), vein, .26)
    stroke = _bezier((.04, .37), [((.19, .54), (.24, .72), (.20, .84))])
    pic.line(position(stroke), .43*body+.57*rim, .29)


def _flower(pic, species, radius, rotation, rng):
    whorls = _FLOWERS[species]
    for layer, (count, fraction, breadth, pigments) in enumerate(whorls):
        for n in range(count):
            angle = rotation + (n+.48*layer)*_TAU/count + rng.uniform(-.035, .035)
            length = radius*fraction*rng.uniform(.966, 1.025)
            _petal(pic, species, _unit(angle), length, length*breadth,
                   rng.uniform(-.072, .072)*length, pigments, rng.uniform(-.045, .045))
    core = radius*(.19 if species in (1, 5) else .146)
    pic.dot((0, 0), core*1.10, (110, 72, 38))
    pic.dot((0, 0), core, (218, 152, 44))
    for i in range(94):
        loc = _unit(i*2.399963+rotation)*core*np.sqrt((i+.4)/94)
        col = ((252, 214, 99), (156, 94, 35), (241, 182, 57))[i % 3]
        pic.dot(loc, core*rng.uniform(.047, .085), col)


def _foliage(pic, rotation, pigments, rng):
    for i in range(3):
        angle = rotation + _TAU*i/3 + rng.uniform(-.17, .17)
        axis, side = _unit(angle), _unit(angle+np.pi/2)
        def xy(x, y):
            return x*axis + y*side
        stem = _bezier(xy(23, 0), [
            (xy(35, -4), xy(50, -6), xy(51, 4)),
            (xy(54, 12), xy(46, 13), xy(47, 8)),
        ])
        pic.line(stem, (57, 86, 52), 1.30)
        pic.line(stem, (137, 150, 73), .42)
        _leaf(pic, xy(34, -2), _unit(angle-.49), 23, 6.4, -1.8, i == 1)
        _leaf(pic, xy(40, -2), _unit(angle+.85), 16, 4.6, 1.4, i != 1)
        if i == 0:
            _bud(pic, xy(49, 4), _unit(angle+.74), 7.4, pigments)


def _filler(pic, angle, pigments):
    axis, side = _unit(angle), _unit(angle+np.pi/2)
    stem = _bezier(-10*axis, [
        (-3*axis+4*side, 5*axis-3*side, 7*axis),
    ])
    pic.line(stem, (111, 131, 65), .85)
    _leaf(pic, -5*axis+side, _unit(angle+1.12), 8.6, 2.7, .6, True)
    _bud(pic, 5*axis, axis, 7.7, pigments)
    _bud(pic, -.5*axis, _unit(angle-.86), 5.8, _CREAM)
    for along, across, radius in [(-8, -4, .9), (-3, -6, .65), (2, 6, .78)]:
        pic.dot(along*axis+across*side, radius, (244, 183, 86))


def _stamp(canvas, pic, cx, cy):
    # Copy all pieces of a stamp cut by the tile boundaries.
    h, w = canvas.shape[:2]
    mask = cv2.bitwise_not(cv2.inRange(pic.image, _PRINT_RED, _PRINT_RED))
    side = mask.shape[0]
    x0, y0 = cx-pic.c, cy-pic.c
    for y in (y0-h, y0, y0+h):
        lo, hi = max(0, y), min(h, y+side)
        if lo >= hi:
            continue
        for x in (x0-w, x0, x0+w):
            left, right = max(0, x), min(w, x+side)
            if left >= right:
                continue
            src = np.s_[lo-y:hi-y, left-x:right-x]
            cv2.copyTo(pic.image[src], mask[src], canvas[lo:hi, left:right])


def _floral_print(size, rng):
    # The small minimum also keeps the drawing legible in preview exports.
    work = max(256, 2*size)
    scale = work/420
    canvas = np.empty((work, work, 3), np.uint8)
    canvas[:] = _PRINT_RED
    species = np.array([[0, 2, 1, 3], [4, 3, 5, 0],
                        [2, 1, 0, 4], [3, 5, 4, 1]])
    for col in range(4):
        for row in range(4):
            kind = species[row, col]
            x = 17 + col*105
            y = 26 + row*105 + (col % 2)*52.5
            colour = _FLOWERS[kind][0][3]
            # Small sprigs sit in the gaps between three large blossoms.
            pic = _Painting(scale, 18)
            _filler(pic, rng.uniform(0, _TAU), colour)
            _stamp(canvas, pic, round(((x+39.4) % 420)*scale),
                   round(((y+52.5) % 420)*scale))
    for col in range(4):
        for row in range(4):
            kind = species[row, col]
            x = 17 + col*105 + rng.uniform(-2.6, 2.6)
            y = 26 + row*105 + (col % 2)*52.5 + rng.uniform(-2.6, 2.6)
            pic = _Painting(scale, 64)
            rotation = rng.uniform(0, _TAU)
            _foliage(pic, rotation+.32, _FLOWERS[kind][0][3], rng)
            radius = rng.uniform(38.5, 42.0) if kind != 4 else rng.uniform(36.5, 39.5)
            _flower(pic, kind, radius, rotation, rng)
            _stamp(canvas, pic, round((x % 420)*scale), round((y % 420)*scale))
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def _dyes(name, ny):
    choices = {
        "haku_border": ((180, 22, 38), (172, 18, 34)),
        "haku_blouse": ((37, 34, 39), (44, 38, 37)),
        "gunyu_floral": ((249, 248, 246), (247, 244, 241)),
        "patuka_yellow": ((255, 204, 17), (239, 182, 9)),
        "patuka_red": ((177, 54, 47), (157, 43, 41)),
        "gunyu_hem": ((37, 78, 61), (34, 69, 52)),
    }
    warp, weft = choices[name]
    a = np.tile(np.float32(warp), (ny, 1))
    b = np.tile(np.float32(weft), (ny, 1))
    if name == "haku_border":
        # At 1.5 picks/mm, the inner 12 picks are black. The next nine
        # picks form the single yellow, green, yellow stripe group.
        b[-12:] = (41, 36, 38)
        a[-12:] = (34, 32, 37)
        for lo, hi, wc, fc in [
            (-21, -18, (209, 147, 34), (227, 166, 43)),
            (-18, -15, (36, 67, 49), (41, 76, 53)),
            (-15, -12, (209, 147, 34), (227, 166, 43)),
        ]:
            a[lo:hi], b[lo:hi] = wc, fc
        a[:3], b[:3] = (144, 20, 34), (153, 21, 34)
    return a, b


def _weave(name, size, seed):
    tile, nx, ny, relief = _SPECS[name]
    w, h = _dimensions(size, tile)
    rng, artist = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    printed = name == "gunyu_floral"
    wrinkles = name.startswith("patuka")
    strip = name in _STRIPS
    zari = name == "gunyu_hem"
    print_map = _floral_print(w, artist) if printed else None
    chart, palette = _ink_chart(name, nx, ny)
    warp_dye, weft_dye = _dyes(name, ny)
    mode = ("nearest" if strip else "wrap", "wrap")
    sx_field = _random_field(rng, chart.shape, (5, 0), mode)
    sy_field = _random_field(rng, chart.shape, (0, 5), mode)
    variation = _random_field(rng, chart.shape, (10, 12), mode)
    wx, zx, dye_x, tint_x = _yarn(rng, nx)
    wy, zy, dye_y, tint_y = _yarn(rng, ny)
    color = np.empty((h, w, 3), np.uint8)
    height = np.empty((h, w), np.float32)
    rough = np.empty_like(height)
    metal = np.empty_like(height) if zari else None
    x = ((np.arange(w, dtype=np.float32)+.5)*(nx/w))[None, :]
    u = x/nx
    phase = rng.uniform(0, _TAU, 6).astype(np.float32)
    bow_y = .096*np.sin(_TAU*3*u+phase[0])+.043*np.sin(_TAU*8*u+phase[1])
    for row in range(0, h, 64):
        rows = slice(row, min(row+64, h))
        y = ((np.arange(rows.start, rows.stop, dtype=np.float32)+.5)*(ny/h))[:, None]
        v = y/ny
        xx = x+.105*np.sin(_TAU*2*v+phase[2])+.049*np.sin(_TAU*7*v+phase[3])
        yy = y+bow_y
        if wrinkles:
            fold = (_TAU*(5*u+2*v)+.94*np.sin(_TAU*(u-2*v)+phase[4])
                    + .71*np.sin(_TAU*3*v+phase[5]))
            ridge = (.5+.5*np.cos(fold))**3
            minor = np.sin(_TAU*(2*u-3*v)+.81*np.sin(_TAU*v+phase[2]))
            xx = xx+.45*np.sin(fold)
            yy = yy+.26*minor
        ix = np.floor(xx).astype(np.int32)
        iy = np.floor(yy).astype(np.int32)
        dx = xx-ix.astype(np.float32)-.5
        dy = yy-iy.astype(np.float32)-.5
        i = ix % nx
        j = np.clip(iy, 0, ny-1) if strip else iy % ny
        i1 = (i+np.where(dx >= 0, 1, -1)) % nx
        j1 = iy+np.where(dy >= 0, 1, -1)
        j1 = np.clip(j1, 0, ny-1) if strip else j1 % ny
        sx = sx_field[j, i]*(1-np.abs(dy))+sx_field[j1, i]*np.abs(dy)
        sy = sy_field[j, i]*(1-np.abs(dx))+sy_field[j, i1]*np.abs(dx)
        ax, ay = np.maximum(0, sx-.6), np.maximum(0, sy-.6)
        cx = np.exp(-5.3*(dx/(wx[i]+.14*ax))**2)
        cy = np.exp(-5.3*(dy/(wy[j]+.14*ay))**2)
        sign = (1-2*((i+j) % 2)).astype(np.float32)
        cross_x = sign*np.cos(np.pi*dy)
        cross_y = -sign*np.cos(np.pi*dx)
        if name == "haku_border":
            # Continuous 2/2 twill phase along each yarn.
            twill = j < ny-12
            cross_x = np.where(twill, np.sin((i-yy+1.5)*(np.pi/2)), cross_x)
            cross_y = np.where(twill, -np.sin((xx-j+.5)*(np.pi/2)), cross_y)
        top_x = (.51*zx[i]+.055*ax)*cx+.14*cross_x
        top_y = (.51*zy[j]+.055*ay)*cy+.14*cross_y
        mix = np.clip(.5+4.8*(top_x-top_y), 0, 1)
        top = np.maximum(top_x, top_y)
        fibre = rng.standard_normal(top.shape, dtype=np.float32)
        wx_rgb = warp_dye[j]*dye_x[i]+tint_x[i]
        wy_rgb = weft_dye[j]*dye_y[j]+tint_y[j]
        cloth = wy_rgb+(wx_rgb-wy_rgb)*mix[..., None]
        fleck = .011*fibre+.013*variation[j, i]
        if printed:
            cloth = print_map[rows]*(.62+.38*cloth/247)
            cloth *= (.933+.128*top+.68*fleck)[..., None]
        else:
            cloth *= (.846+.292*top+fleck)[..., None]
        level = .065+.86*top+.007*fibre
        gloss = .848+.077*(.53-top)+.012*fibre
        if wrinkles:
            level = .045+.45*top+.31*ridge+.098*(1+minor)+.006*fibre
            cloth *= (.972+.044*ridge+.014*minor)[..., None]
        if len(palette) > 1:
            ink = chart[j, i]
            left = chart[j, (i-1) % nx] != ink
            right = chart[j, (i+1) % nx] != ink
            cap = np.minimum(np.where(left, (.5+dx)*5, 1),
                             np.where(right, (.5-dx)*5, 1)).clip(0, 1)
            rib = np.maximum(0, 1-(dy/.5)**2)
            tie = ((i+2*j) % (6 if zari else 4) == 0)*np.exp(-13*dx**2)
            cover = (ink != 0)*cap*np.minimum(1, 3.4*rib)*(1-.51*tie)
            lit = .91+.11*rib-.09*tie+.016*sy+.012*fibre
            thread = palette[ink]*lit[..., None]*dye_y[j]
            cloth += cover[..., None]*(thread-cloth)
            level += cover*(.69+.20*rib-.085*tie-level)
            gloss += cover*((.38 if zari else .80)+.015*fibre-gloss)
            if zari:
                metal[rows] = .86*cover
        color[rows] = np.clip(cloth+.5, 0, 255).astype(np.uint8)
        height[rows] = np.clip(level, 0, 1)
        rough[rows] = np.clip(gloss, 0, 1)
    return dict(color=color, height=height, height_mm=relief, rough=rough,
                metal=metal, tile_m=list(tile))


def haku_border(size=2048, seed=7):
    return _weave("haku_border", size, seed)


def haku_blouse(size=2048, seed=7):
    return _weave("haku_blouse", size, seed)


def gunyu_floral(size=2048, seed=7):
    return _weave("gunyu_floral", size, seed)


def patuka_yellow(size=2048, seed=7):
    return _weave("patuka_yellow", size, seed)


def patuka_red(size=2048, seed=7):
    return _weave("patuka_red", size, seed)


def gunyu_hem(size=2048, seed=7):
    return _weave("gunyu_hem", size, seed)


TEXTURES = {fn.__name__: fn for fn in
            (haku_border, haku_blouse, gunyu_floral, patuka_yellow,
             patuka_red, gunyu_hem)}


def _export(outdir, names, size, sheet):
    if isinstance(names, str):
        names = [names]
    selected = list(TEXTURES) if names is None else list(dict.fromkeys(names))
    if not selected:
        raise ValueError("select at least one texture")
    unknown = set(selected).difference(TEXTURES)
    if unknown:
        raise ValueError("unknown textures: "+", ".join(sorted(unknown)))
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out/"textures.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    panels = []
    for name in selected:
        data = TEXTURES[name](size=2048 if size is None else size)
        normal = _normals(data, name in _STRIPS)
        for key in ("color", "normal", "rough", "metal"):
            pixels = normal if key == "normal" else data[key]
            if pixels is None:
                continue
            if pixels.dtype != np.uint8:
                pixels = np.rint(255*pixels).astype(np.uint8)
            Image.fromarray(pixels).save(out/f"{name}_{key}.png", compress_level=2)
        manifest[name] = {"tile_m": data["tile_m"], "height_mm": data["height_mm"],
                          "wrap_u": True, "wrap_v": name not in _STRIPS}
        if sheet is not None:
            panels.append(_preview(data, normal))
        del data, pixels, normal
    manifest_path.write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    if panels:
        cols = min(2, len(panels))
        page = Image.new("RGB", (cols*544, ((len(panels)+cols-1)//cols)*272), (34, 32, 31))
        for i, panel in enumerate(panels):
            page.paste(panel, (8+i % cols*544, 8+i//cols*272))
        path = Path(sheet)
        path.parent.mkdir(parents=True, exist_ok=True)
        page.save(path, quality=94)


def save_all(outdir, names=None, size=None):
    """Save selected maps and update their entries in textures.json."""
    _export(outdir, names, size, None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outdir")
    parser.add_argument("names", nargs="*", metavar="name")
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--sheet", metavar="sheet.jpg")
    args = parser.parse_args()
    _export(args.outdir, args.names or None, args.size, args.sheet)
