"""Procedural cloth maps for Cycles and three.js.

Image row 0 is v=1 (top). For a strip, v=1 is the hem edge and is
the FIRST image row. Strips repeat along u. Other cloths repeat on both axes.
The warp runs along v and the weft along u in these maps.

Tile sizes are in metres. Height is linear, with its full range in mm.
Colour is sRGB. Roughness, metalness and OpenGL tangent normals are data.
The charts are original garment-scale interpretations, not object facsimiles.
"""

import argparse
import json
import operator
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


# Colours are dyed yarn colours in sRGB. Chart index zero shows the ground.
_IVORY = (225, 211, 177)
_RED = (164, 44, 43)
_BRICK = (121, 39, 43)
_ORANGE = (208, 107, 43)
_INK = (43, 39, 43)
_LEAF = (57, 96, 70)
_GOLD = (195, 151, 68)
_PALE_GOLD = (225, 187, 102)
_STRIPS = {"haku_border", "ga_border", "gunyu_border"}

# Warp and weft counts fix thread size independent of export resolution.
# Entries give metres, ends, picks, warp dye, weft dye and relief in mm.
_CLOTH = {
    "haku_ground": ((.08, .08), 112, 112, (36, 34, 40), (46, 39, 36), .44),
    "haku_border": ((.16, .10), 224, 144, (141, 39, 40), (166, 46, 39), .58),
    "white_cotton": ((.08, .08), 100, 100, (224, 218, 201), (235, 226, 208), .56),
    "ga_border": ((.12, .06), 160, 80, (224, 218, 201), (235, 226, 208), .58),
    "dhaka_red": ((.24, .24), 320, 320, (221, 208, 179), (236, 225, 198), .64),
    "dhaka_multi": ((.24, .24), 320, 320, (137, 41, 49), (167, 51, 50), .64),
    "gunyu_sari": ((.20, .20), 288, 288, (136, 34, 46), (161, 43, 49), .48),
    "gunyu_border": ((.20, .12), 288, 168, (132, 36, 46), (159, 44, 47), .62),
}
_VELVET = {
    "velvet_red": (151, 38, 48),
    "velvet_maroon": (92, 34, 50),
    "velvet_green": (39, 79, 60),
    "velvet_black": (37, 35, 40),
}
_TAU = np.float32(2 * np.pi)


def _dimensions(size, tile):
    size = operator.index(size)
    if size < 1:
        raise ValueError("size must be a positive integer")
    return tuple(max(1, round(size * length / max(tile))) for length in tile)


def _indices(chart):
    return np.indices(chart.shape, dtype=np.int32)


def _distance(x, period, offset=0):
    return np.abs((x - offset + period // 2) % period - period // 2)


def _haku_chart(a):
    # Based on the broad red woven hem of Newar haku patasi and the fine
    # pick stripes of decorated borders. This lozenge draft is interpretive.
    y, x = _indices(a)
    for row, width, colour in [
        (3, 2, 1), (8, 1, 2), (11, 2, 3), (16, 1, 2),
        (28, 1, 3), (32, 2, 1), (37, 1, 3), (99, 1, 1),
        (104, 1, 3), (119, 1, 3), (123, 2, 1), (133, 2, 2),
        (139, 1, 1),
    ]:
        a[row:row + width] = colour
    for row, shift in [(22, 0), (112, 7)]:
        d = _distance(x, 14, shift) + np.abs(y - row)
        a[d == 4] = 1
        a[d <= 2] = 3
        a[(np.abs(y - row) == 0) & (_distance(x, 14, shift + 7) <= 1)] = 2
    return [(0, 0, 0), (107, 36, 40), (189, 77, 49), (210, 136, 87)]


def _ga_chart(a):
    y, x = _indices(a)
    for row, width, colour in [
        (2, 2, 2), (6, 3, 1), (11, 1, 2), (15, 5, 1), (22, 1, 1),
        (35, 1, 2), (39, 3, 1), (45, 1, 2), (58, 2, 1), (64, 1, 2),
        (69, 1, 1),
    ]:
        a[row:row + width] = colour
    d = _distance(x, 16) + np.abs(y - 28)
    a[d <= 4] = 1
    a[d <= 1] = 2
    a[(_distance(x, 16, 8) <= 1) & (y == 28)] = 2
    a[(_distance(x, 10) + np.abs(y - 52) <= 2)] = 1
    return [(0, 0, 0), _RED, _INK]


def _dhaka_chart(a, multi):
    # Each coordinate is one end or pick. The inlay stops on whole ends.
    # Wide fields alternate with narrow guards, like bands in a Dhaka draft.
    palette = ([(0, 0, 0), _IVORY, _ORANGE, _INK, (90, 139, 97),
                (199, 84, 109)] if multi else
               [(0, 0, 0), _RED, _ORANGE, _INK, _LEAF, _BRICK])
    heights = (54, 24, 40, 28, 48, 36, 54, 36)
    periods = (64, 32, 40, 32, 64, 40, 64, 40)
    start = 0
    for band, (h, p) in enumerate(zip(heights, periods)):
        b = a[start:start + h]
        start += h
        y, x = _indices(b)
        x = x + (p // 4 if band % 3 else 0)
        u = _distance(x, p)
        w = np.abs(y - h // 2)
        # Two-end steps let the ground show clearly between nested shapes.
        s = u // 2
        t = w // 2
        if band == 0:
            d = s + t
            b[d <= 11] = 1
            b[(d == 9) | (d == 8)] = 2
            b[d == 7] = 0
            b[d <= 5] = 3
            b[d <= 3] = 4
            b[d <= 1] = 2
            b[(_distance(x, p, p // 2) // 2 + t <= 3)] = 5
        elif band == 1:
            # Two colours follow one continuous stepped lightning line.
            ridge = 4 + 2 * (u // 3)
            b[(y >= ridge) & (y < ridge + 3)] = 3
            b[(y >= ridge + 3) & (y < ridge + 6)] = 2
        elif band == 2:
            foot = 32 - y
            steps = 16 - 4 * (np.maximum(foot, 0) // 6)
            mask = (foot >= 0) & (u <= steps)
            b[mask] = 1
            b[mask & (u > steps - 3)] = 3
            b[mask & (u // 2 + np.abs(y - 27) // 2 <= 3)] = 2
            b[(u <= 1) & (y >= 5) & (y <= 10)] = 4
        elif band == 3:
            b[((s <= 2) & (t <= 4)) | ((s <= 5) & (t <= 1))] = 4
            b[(s + t <= 2)] = 2
            b[(_distance(x, p, 16) + w <= 4)] = 3
        elif band == 4:
            # Opposed stepped triangles join at a narrow waist.
            body = (t <= 8) & (s <= t + 1)
            b[body] = 5
            b[body & (s >= t - 1)] = 1
            b[body & (t >= 6)] = 2
            b[body & (t == 6)] = 3
            side = _distance(x, p, 32) // 2 + t
            b[side <= 7] = 4
            b[side <= 5] = 0
            b[side <= 3] = 1
        elif band == 5:
            ridge = 6 + 2 * (u // 3)
            b[np.abs(y - ridge) <= 2] = 1
            b[np.abs(y - (h - ridge)) <= 2] = 3
            b[(u + w <= 4)] = 2
        elif band == 6:
            # Four satellite lozenges frame a stepped central rosette.
            d = s + t
            b[(d <= 10) & ((s <= 4) | (t <= 4))] = 3
            b[(d <= 8) & ((s <= 3) | (t <= 3))] = 1
            b[d <= 4] = 2
            b[d <= 1] = 4
            satellite = np.abs(s - 8) + np.abs(t - 5)
            b[satellite <= 3] = 4
            b[satellite <= 1] = 2
            b[(_distance(x, p, 32) // 2 + t <= 5)] = 5
        else:
            d = s + t
            b[(d <= 7) & (d >= 5)] = 2
            b[d <= 3] = 4
            b[d <= 1] = 3
            b[(_distance(x, p, 20) // 2 + t <= 3)] = 1
        b[:3] = 0
        b[-3:] = 0
        b[0] = 3 if band % 2 == 0 else 5
        b[-2] = 2
        b[2, ((x[0] // 4) % 2) == 0] = 1
    return palette


def _butta_chart(a):
    y, x = _indices(a)
    r = (y + 24) % 48 - 24
    u = (x + 24 * ((y + 24) // 48) + 24) % 48 - 24
    # Small flowering sprig with a bud, two leaves and a tied foot.
    a[(np.abs(u) <= 1) & (r >= -3) & (r <= 7)] = 1
    a[(np.abs(u) + np.abs(r + 5) <= 4)] = 2
    a[(np.abs(u - 4) + np.abs(r - 1 + (u - 4) // 2) <= 3)] = 1
    a[(np.abs(u + 4) + np.abs(r - 3 - (u + 4) // 2) <= 3)] = 2
    a[(np.abs(u) <= 3) & (r == 7)] = 2
    return [(0, 0, 0), _GOLD, _PALE_GOLD]


def _curve(start, segments):
    t = np.linspace(0, 1, 20)[:, None]
    p = np.array(start)
    points = [p[None, :]]
    for c1, c2, end in segments:
        q = np.array(end)
        points.append((1-t)**3*p + 3*(1-t)**2*t*np.array(c1)
                      + 3*(1-t)*t*t*np.array(c2) + t**3*q)
        p = q
    return np.rint(np.concatenate(points)).astype(np.int32)


def _zari_chart(a):
    # The mango has a curled tip, an open centre and a flowering stem.
    outline = _curve((12, 82), [
        ((7, 73), (10, 59), (22, 53)),
        ((32, 48), (48, 54), (49, 37)),
        ((50, 28), (41, 26), (38, 33)),
        ((37, 25), (45, 20), (53, 25)),
        ((67, 34), (59, 53), (53, 64)),
        ((48, 77), (48, 89), (33, 94)),
        ((24, 97), (15, 92), (12, 82)),
    ])
    centre = _curve((19, 80), [
        ((15, 70), (20, 60), (32, 59)),
        ((40, 58), (49, 54), (53, 47)),
        ((48, 60), (45, 80), (34, 86)),
        ((26, 91), (21, 86), (19, 80)),
    ])
    for ox in range(0, a.shape[1], 72):
        off = np.array([ox, 0], dtype=np.int32)
        cv2.fillPoly(a, [outline + off], 1)
        cv2.polylines(a, [outline + off], True, 2, 1)
        cv2.fillPoly(a, [centre + off], 0)
        cv2.polylines(a, [centre + off], True, 2, 1)
        cv2.line(a, (ox+23, 84), (ox+36, 64), 1, 2)
        for px, py, rx, ry in [(36, 64, 4, 3), (26, 72, 3, 2),
                               (36, 74, 3, 2), (62, 93, 5, 2)]:
            cv2.ellipse(a, (ox+px, py), (rx, ry), -30, 0, 360, 2, -1)
    y, x = _indices(a)
    vine = np.rint(98 + 6*np.sin(_TAU*(x % 72)/72)).astype(np.int32)
    a[np.abs(y - vine) <= 1] = 1
    stem = (x % 72) - 23
    a[(stem >= 0) & (stem <= 7) & (np.abs(y - (91+2*stem)) <= 1)] = 1
    for row, width, color in [(3, 3, 1), (9, 1, 2), (13, 4, 1),
                               (20, 1, 2), (109, 1, 2), (113, 4, 1),
                               (121, 2, 2), (126, 2, 1)]:
        a[row:row+width] = color
    u = _distance(x, 36)
    tip = 160 - 4 * (u // 2)
    a[(y >= 128) & (y <= tip)] = 1
    a[(y >= 130) & (y <= tip-4)] = 0
    a[(y >= 131) & (y <= tip-13)] = 2
    return [(0, 0, 0), _GOLD, _PALE_GOLD]


def _draft(name, ny, nx):
    a = np.zeros((ny, nx), np.uint8)
    if name == "haku_border":
        palette = _haku_chart(a)
    elif name == "ga_border":
        palette = _ga_chart(a)
    elif name.startswith("dhaka"):
        palette = _dhaka_chart(a, name.endswith("multi"))
    elif name == "gunyu_sari":
        palette = _butta_chart(a)
    elif name == "gunyu_border":
        palette = _zari_chart(a)
    else:
        palette = [(0, 0, 0)]
    return a, np.asarray(palette, dtype=np.float32)


def _random_field(rng, shape, sigma, mode):
    field = rng.standard_normal(shape, dtype=np.float32)
    field = gaussian_filter(field, sigma, mode=mode)
    return np.clip((field - field.mean()) / max(float(field.std()), .001),
                   -3.0, 3.0)


def _yarn(rng, count):
    # Width, crown and dye vary independently from yarn to yarn.
    return (rng.uniform(.91, 1.09, count).astype(np.float32),
            rng.uniform(.91, 1.09, count).astype(np.float32),
            rng.normal(1, .034, (count, 1)).astype(np.float32),
            rng.normal(0, 1.7, (count, 3)).astype(np.float32))


def _woven(name, size, seed):
    tile, nx, ny, warp, weft, relief = _CLOTH[name]
    width, height = _dimensions(size, tile)
    rng = np.random.default_rng(seed)
    chart, palette = _draft(name, ny, nx)
    strip = name in _STRIPS
    mode = ("nearest" if strip else "wrap", "wrap")
    slub_x = _random_field(rng, chart.shape, (4.8, 0), mode)
    slub_y = _random_field(rng, chart.shape, (0, 5.3), mode)
    shade = _random_field(rng, chart.shape, (9, 12), mode)
    wx, zx, dye_x, tint_x = _yarn(rng, nx)
    wy, zy, dye_y, tint_y = _yarn(rng, ny)
    warp_rgb = np.asarray(warp, np.float32) * dye_x + tint_x
    weft_rgb = np.asarray(weft, np.float32) * dye_y + tint_y
    gold = name.startswith("gunyu")
    color = np.empty((height, width, 3), np.uint8)
    z = np.empty((height, width), np.float32)
    rough = np.empty_like(z)
    metal = np.empty_like(z) if gold else None
    x = ((np.arange(width, dtype=np.float32) + .5) * (nx/width))[None, :]
    xp = x / nx
    phases = rng.uniform(0, 2*np.pi, 4).astype(np.float32)
    bend_y = .105*np.sin(_TAU*3*xp + phases[0]) + .047*np.sin(_TAU*11*xp + phases[1])
    # Work in short row groups to keep the full resolution memory cost low.
    for row in range(0, height, 96):
        rows = slice(row, min(height, row + 96))
        y = ((np.arange(rows.start, rows.stop, dtype=np.float32) + .5)
             * (ny/height))[:, None]
        yp = y / ny
        xx = x + .115*np.sin(_TAU*2*yp + phases[2]) + .043*np.sin(_TAU*9*yp + phases[3])
        yy = y + bend_y
        i0 = np.floor(xx).astype(np.int32)
        j0 = np.floor(yy).astype(np.int32)
        dx = xx - i0.astype(np.float32) - .5
        dy = yy - j0.astype(np.float32) - .5
        i = i0 % nx
        j = np.clip(j0, 0, ny-1) if strip else j0 % ny
        # Interpolate along each strand to make the slubs taper.
        k = j0 + np.where(dy >= 0, 1, -1)
        k = np.clip(k, 0, ny-1) if strip else k % ny
        l = (i + np.where(dx >= 0, 1, -1)) % nx
        sx = slub_x[j, i]*(1-np.abs(dy)) + slub_x[k, i]*np.abs(dy)
        sy = slub_y[j, i]*(1-np.abs(dx)) + slub_y[j, l]*np.abs(dx)
        ax = np.maximum(sx-.55, 0)
        ay = np.maximum(sy-.55, 0)
        crown_x = np.exp(-5.6*(dx/(wx[i]+.12*ax))**2)
        crown_y = np.exp(-5.6*(dy/(wy[j]+.12*ay))**2)
        sign = (1 - 2*((i+j) % 2)).astype(np.float32)
        top_x = (.51*zx[i]+.055*ax)*crown_x + .125*sign*np.cos(np.pi*dy)
        top_y = (.51*zy[j]+.055*ay)*crown_y - .125*sign*np.cos(np.pi*dx)
        mix = np.clip(.5 + 5*(top_x-top_y), 0, 1)
        base = np.maximum(top_x, top_y)
        cotton = weft_rgb[j] + mix[..., None]*(warp_rgb[i]-weft_rgb[j])
        if name == "gunyu_border":
            green = (j >= 19) & (j <= 110)
            cotton[green] *= np.array([.33, 1.37, 1.03], np.float32)
        grain = rng.standard_normal(base.shape, dtype=np.float32)
        tone = .79 + .30*base + .018*shade[j, i] + .012*grain
        cotton *= tone[..., None]
        level = .07 + .83*base
        gloss = (.66 if gold else .85) + .065*(.5-base) + .014*grain
        if len(palette) > 1:
            ink = chart[j, i]
            # Bind long weft floats every fifth or seventh end.
            # Restart the binding phase at each tile boundary on the grid.
            pitch = 6 if nx % 6 == 0 else (7 if nx % 7 == 0 else 5)
            bind = ((i+2*j) % pitch == 0)
            left = chart[j, (i-1) % nx] != ink
            right = chart[j, (i+1) % nx] != ink
            ends = np.clip(5*(.5+dx*left-dx*right), 0, 1)
            ends = np.where(left & right, np.clip(5*(.5-np.abs(dx)), 0, 1), ends)
            ridge = np.maximum(0, 1-(dy/.50)**2)
            coverage = np.clip(3.5*ridge, 0, 1)*ends*(ink != 0)
            tuck = bind * np.exp(-12*dx**2)
            coverage *= 1-.55*tuck
            sheen = (.89 + .13*ridge - .075*tuck + .015*grain
                     + .018*sy + .012*shade[j, i])
            overlay = palette[ink]*sheen[..., None]*dye_y[j]
            cotton += coverage[..., None]*(overlay-cotton)
            level += coverage*(.69+.22*ridge-.08*tuck-level)
            gloss += coverage*((.39 if gold else .79)+.025*grain-gloss)
            if gold:
                metal[rows] = .83*coverage
        color[rows] = np.clip(cotton+.5, 0, 255).astype(np.uint8)
        z[rows] = np.clip(level+.008*grain, 0, 1)
        rough[rows] = np.clip(gloss, 0, 1)
    return dict(color=color, height=z, height_mm=relief, rough=rough,
                metal=metal, tile_m=list(tile))


def _noise_coordinates(n, cells):
    p = (np.arange(n, dtype=np.float32)+.5)*(cells/n)
    q = np.floor(p).astype(np.int32)
    f = p - q.astype(np.float32)
    return q % cells, f*f*(3-2*f)


def _nap_layer(rng, size, cols, rows):
    lattice = rng.standard_normal((rows, cols), dtype=np.float32)
    ix, fx = _noise_coordinates(size, cols)
    iy, fy = _noise_coordinates(size, rows)
    jx = (ix+1) % cols
    result = np.empty((size, size), np.float32)
    for r in range(0, size, 128):
        s = slice(r, min(r+128, size))
        lo = iy[s, None]
        hi = (lo+1) % rows
        a = lattice[lo, ix]*(1-fx) + lattice[lo, jx]*fx
        b = lattice[hi, ix]*(1-fx) + lattice[hi, jx]*fx
        result[s] = a + (b-a)*fy[s, None]
    return result


def _velvet(name, size, seed):
    size, _ = _dimensions(size, (.25, .25))
    rng = np.random.default_rng(seed)
    # Cut pile masks the binding. Its rows still follow the loom spacing.
    drift = _nap_layer(rng, size, 9, 7)
    drift += .35*_nap_layer(rng, size, 35, 24)
    tufts = _nap_layer(rng, size, 352, 320)
    tips = _nap_layer(rng, size, 1152, 592)
    x = (np.arange(size, dtype=np.float32)+.5)[None, :]/size
    ends = rng.normal(1, .054, 352).astype(np.float32)
    picks = rng.normal(1, .043, 320).astype(np.float32)
    color = np.empty((size, size, 3), np.uint8)
    z = np.empty((size, size), np.float32)
    rough = np.empty_like(z)
    rgb = np.array(_VELVET[name], np.float32)
    for r in range(0, size, 96):
        s = slice(r, min(size, r+96))
        y = (np.arange(s.start, s.stop, dtype=np.float32)+.5)[:, None]/size
        lay = np.tanh(.8*drift[s])
        u = 352*x + .19*lay + .08*np.sin(_TAU*3*y)
        v = 320*y + .065*np.sin(_TAU*4*x)
        binding = np.cos(_TAU*u)*np.cos(_TAU*v)
        yarn = ends[np.floor(u).astype(np.int32) % 352]*picks[np.floor(v).astype(np.int32) % 320]
        grain = rng.standard_normal(lay.shape, dtype=np.float32)
        fuzz = .065*tips[s] + .032*grain
        tone = (.92 + .17*lay + .053*tufts[s] + fuzz + .017*binding)*(.66+.34*yarn)
        color[s] = np.clip(rgb*tone[..., None]+.5, 0, 255).astype(np.uint8)
        z[s] = np.clip(.51 + .073*tufts[s] + .046*lay + fuzz + .032*binding, 0, 1)
        rough[s] = np.clip(.857 + .036*lay + .018*tips[s] + .009*grain, .75, .95)
    return dict(color=color, height=z, height_mm=.65, rough=rough,
                metal=None, tile_m=[.25, .25])


def _entry(name, render):
    def texture(size=2048, seed=7):
        return render(name, size, seed)
    texture.__name__ = name
    return texture


TEXTURES = {name: _entry(name, _woven) for name in _CLOTH}
TEXTURES.update({name: _entry(name, _velvet) for name in _VELVET})
globals().update(TEXTURES)


def _normals(data, strip):
    z = data["height"]
    h, w = z.shape
    tw, th = data["tile_m"]
    relief = data["height_mm"] * .001
    # v rises against the image rows. The y component gains a plus sign.
    nx = (np.roll(z, 1, axis=1)-np.roll(z, -1, axis=1))*(.5*w*relief/tw)
    ny = (np.roll(z, -1, axis=0)-np.roll(z, 1, axis=0))*(.5*h*relief/th)
    if strip and h > 1:
        ny[0] = (z[1]-z[0])*(h*relief/th)
        ny[-1] = (z[-1]-z[-2])*(h*relief/th)
    inv = 1/np.sqrt(1+nx*nx+ny*ny)
    normal = np.empty((h, w, 3), np.uint8)
    for c, component in enumerate((nx*inv, ny*inv, inv)):
        normal[..., c] = np.rint((component+1)*127.5).astype(np.uint8)
    return normal


def _preview(data, normal):
    color = data["color"]
    h, w = color.shape[:2]
    panel = Image.new("RGB", (528, 256), (47, 44, 43))
    full = Image.fromarray(color)
    full.thumbnail((256, 256), Image.Resampling.LANCZOS)
    panel.paste(full, ((256-full.width)//2, (256-full.height)//2))
    # The detail is three times the overview scale on the long axis.
    side = max(1, min(h, w, round(max(h, w)/3)))
    r, c = (h-side)//2, (w-side)//2
    area = np.s_[r:r+side, c:c+side]
    n = normal[area].astype(np.float32)/127.5 - 1
    diffuse = np.maximum(0, -.54*n[..., 0]+.57*n[..., 1]+.62*n[..., 2])
    srgb = color[area].astype(np.float32)/255
    linear = np.where(srgb <= .04045, srgb/12.92, ((srgb+.055)/1.055)**2.4)
    linear *= (.46+.85*diffuse)[..., None]
    lit = np.where(linear <= .0031308, 12.92*linear, 1.055*linear**(1/2.4)-.055)
    detail = Image.fromarray(np.clip(255*lit+.5, 0, 255).astype(np.uint8))
    panel.paste(detail.resize((256, 256), Image.Resampling.LANCZOS), (272, 0))
    return panel


def _export(outdir, names, size, sheet):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    selected = list(TEXTURES) if names is None else list(dict.fromkeys(names))
    if not selected:
        raise ValueError("select at least one texture")
    unknown = set(selected).difference(TEXTURES)
    if unknown:
        raise ValueError("unknown textures: " + ", ".join(sorted(unknown)))
    manifest = {}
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
        del data, normal, pixels
    (out/"textures.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    if panels:
        cols = 2 if len(panels) > 1 else 1
        page = Image.new("RGB", (cols*544, ((len(panels)+cols-1)//cols)*272), (34, 32, 31))
        for i, panel in enumerate(panels):
            page.paste(panel, (8+(i % cols)*544, 8+(i//cols)*272))
        path = Path(sheet)
        path.parent.mkdir(parents=True, exist_ok=True)
        page.save(path, quality=94)


def save_all(outdir, names=None, size=None):
    """Write the selected texture sets and their metric tile metadata."""
    _export(outdir, [names] if isinstance(names, str) else names, size, None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outdir")
    parser.add_argument("names", nargs="*", metavar="name")
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--sheet", metavar="sheet.jpg")
    args = parser.parse_args()
    _export(args.outdir, args.names or None, args.size, args.sheet)
