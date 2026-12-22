"""Procedural colour and relief maps for Nepali dress and a display figure.

Image row 0 is v=1 (top). For a strip, v=1 is the hem edge and is the
FIRST image row. All four maps in this module repeat along both axes.
The warp and the velvet nap run along v. Tile dimensions are in metres.
Colour is sRGB. Height and roughness are linear. Normals are OpenGL +Y.

The phariya print is an original sprig drawing based on the supplied
description. The printed flowers share the relief of the ground cloth.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from textures_a2 import (
    _Painting, _PRINT_RED, _bezier, _dimensions, _leaf, _normals,
    _petal, _preview, _random_field, _side, _stamp, _unit, _yarn,
)


_TAU = 2*np.pi
_RED = (210, 24, 34)
_PIGMENTS = (
    ((42, 28, 99), (53, 64, 177), (151, 158, 237)),
    ((20, 76, 68), (30, 144, 112), (119, 215, 169)),
    ((102, 26, 86), (168, 54, 148), (232, 153, 211)),
    ((160, 70, 26), (236, 163, 37), (255, 226, 119)),
)
_STEM = (221, 165, 50)
_STEM_LIGHT = (246, 201, 89)


def _paste_flower(pic, flower, position):
    x, y = pic.points(position) - flower.c
    h, w = flower.image.shape[:2]
    mask = cv2.bitwise_not(cv2.inRange(flower.image, _PRINT_RED, _PRINT_RED))
    cv2.copyTo(flower.image, mask, pic.image[y:y+h, x:x+w])


def _heart(pic, radius, golden, rng):
    dark, body, pollen = (
        ((127, 67, 41), (223, 151, 47), (255, 223, 124)) if golden else
        ((99, 30, 66), (166, 47, 98), (252, 187, 102))
    )
    pic.dot((0, 0), radius, dark)
    pic.dot((.1, -.15), .82*radius, body)
    phase = rng.uniform(0, _TAU)
    for n in range(17):
        axis = _unit(phase+_TAU*n/17)
        side = _side(axis)
        tip = rng.uniform(1.18, 1.65)*radius*axis
        filament = _bezier(.52*radius*axis, [
            (.79*radius*axis+.32*side, tip+.61*side, tip),
        ], samples=7)
        pic.line(filament, (240, 181, 95) if golden else (216, 119, 141), .29)
        pic.dot(tip, rng.uniform(.36, .55), pollen)
    for n in range(31):
        pos = .78*radius*np.sqrt((n+.5)/31)*_unit(n*2.399963+phase)
        pic.dot(pos, .22 if n % 3 else .31, pollen if n % 3 else dark)


def _blossom(scale, kind, angle, radius, rng):
    pic = _Painting(scale, radius*1.46)
    pigments = _PIGMENTS[kind]
    count = (6, 5, 7, 6)[kind]
    # The final petals overlap the bases of their neighbours.
    for n in range(count):
        direction = _unit(angle+_TAU*n/count+rng.uniform(-.035, .035))
        length = radius*rng.uniform(.959, 1.012)
        breadth = ( .68, .79, .59, .67 )[kind]
        _petal(pic, 0, direction, length, breadth*length,
               rng.uniform(-1.6, 1.6), pigments, rng.uniform(-.037, .037))
    _heart(pic, radius*.154, kind in (0, 2), rng)
    return pic


def _side_flower(scale, kind, angle, rng):
    pic = _Painting(scale, 24)
    pigments = _PIGMENTS[kind]
    for tilt, length, breadth, wash in [
        (-.56, 13.7, .41, -.06), (.43, 14.4, .40, -.035),
        (-.24, 16.4, .43, .015), (.12, 15.4, .43, .045),
    ]:
        _petal(pic, 0, _unit(angle+tilt), length, breadth*length,
               rng.uniform(-.65, .65), pigments, wash)
    axis = _unit(angle)
    side = _side(axis)
    hull = np.array([-1.3*axis, 3.5*axis-3.3*side, 6.6*axis-3.8*side,
                     3.8*axis-.6*side, 6.2*axis+.5*side,
                     3.1*axis+1.0*side, 4.7*axis+3.6*side])
    pic.fill(hull, (41, 113, 73))
    pic.line([-axis, 3.9*axis], (166, 163, 77), .36)
    return pic


def _fern(pic, start, angle, length, width, curl, phase):
    axis = _unit(angle)
    side = _side(axis)

    def spine(t):
        return start+length*t*axis+curl*np.sin(np.pi*t)*side

    t = np.linspace(0, 1, 33)
    rib = (start+length*t[:, None]*axis
           + curl*np.sin(np.pi*t)[:, None]*side)
    pic.line(rib, (171, 115, 38), .91)
    pic.line(rib, _STEM_LIGHT, .44)
    for n in range(12):
        for sign in (-1, 1):
            t0 = .12+.068*n+.013*sign
            foot = spine(t0)
            spread = width*(np.sin(np.pi*t0)**.66)*(1.12-.36*t0)
            spread *= 1+.064*np.sin(phase+1.7*n)
            tip = spine(min(1., t0+.11))+sign*spread*side
            chord = tip-foot
            cross = _side(chord)/max(np.linalg.norm(chord), .01)
            fat = .57+.44*np.sin(np.pi*t0)
            blade = _bezier(foot, [
                (foot+.19*chord+fat*cross, tip-.25*chord+fat*cross, tip),
                (tip-.18*chord-.21*cross, foot+.35*chord-fat*cross, foot),
            ], samples=6)
            col = (242, 184, 53) if (n+sign) % 3 else (251, 207, 85)
            pic.fill(blade, col)
    pic.line([spine(.90), spine(1.)], (252, 209, 94), .53)


def _sprig(scale, kind, angle, ordinal, rng):
    pic = _Painting(scale, 66)
    axis, side = _unit(angle), _unit(angle+np.pi/2)

    def xy(x, y):
        return x*axis+y*side

    def stem(start, a, b, end):
        curve = _bezier(xy(*start), [(xy(*a), xy(*b), xy(*end))])
        pic.line(curve, (174, 113, 39), 1.05)
        pic.line(curve, _STEM_LIGHT, .58)

    stem((-19, 13), (-9, 18), (5, 0), (25, 6))
    stem((0, 9), (7, 6), (10, -4), (13, -8))
    stem((-4, 12), (-3, 17), (0, 19), (4, 23))
    _fern(pic, xy(8, 5), angle+.12, 38, 6.3, -2.8, .8)
    _fern(pic, xy(2, 10), angle+.70, 35, 6.1, 2.0, 2.1)
    if ordinal % 3 == 0:
        _fern(pic, xy(-17, 0), angle-2.64, 27, 4.6, -1.8, 1.3)

    leaf_specs = [
        ((-19, 4), 2.57, 26, 5.5, -1.9),
        ((-11, 10), 1.92, 23, 5.7, 2.0),
        ((2, 11), 1.43, 20, 4.9, -1.3),
        ((5, -7), -1.33, 23, 5.0, 1.3),
        ((20, 4), -.35, 19, 4.2, -1.4),
    ]
    count = (4, 5, 4, 3, 5)[ordinal % 5]
    for k, (base, turn, length, width, curl) in enumerate(leaf_specs[:count]):
        _leaf(pic, xy(*base), _unit(angle+turn), length, width, curl, k % 2 == 0)

    bud_kind = (2, 0, 2, 3)[kind] if ordinal % 4 == 0 else kind
    bud = _side_flower(scale, bud_kind, angle-.74, rng)
    _paste_flower(pic, bud, xy(13, -7))
    main = _blossom(scale, kind, angle+rng.uniform(-1.2, 1.2),
                    rng.uniform(21.6, 23.1), rng)
    _paste_flower(pic, main, xy(-12, -4))
    for x, y, r in [(-27, 18, .70), (-29, 20.6, .48), (-29.3, 17.2, .41),
                    (24, -3, .66), (26.8, -3.7, .47), (24.8, -5.7, .38),
                    (8, 29, .62), (10.2, 30, .40)]:
        pic.dot(xy(x, y), r, (252, 237, 202))
    return pic


def _layout(rng):
    # Six columns allow the half-drop to close across the horizontal seam.
    # Check blossom and foliage clearances across both tile boundaries.
    kinds = ((0, 1, 2, 0, 3, 1), (2, 0, 1, 2, 0, 3),
             (1, 2, 0, 1, 2, 0), (0, 3, 1, 0, 1, 2))
    anchors = []
    for row in range(4):
        for col in range(6):
            center = np.array([9+col*400/6, 18+row*100+50*(col % 2)])
            anchors.append((center+rng.uniform(-1.6, 1.6, 2), kinds[row][col]))
    local = np.array([[-12, -4], [21, -15], [35, 8], [23, 28],
                      [-33, 14], [-17, 25], [10, -24]])
    radii = np.array([24.5, 10., 10., 8., 7., 7., 5.])
    initial = rng.uniform(0, _TAU, len(anchors))

    def footprints(index, theta):
        return (anchors[index][0]+local[:, :1]*_unit(theta)
                +local[:, 1:]*_side(_unit(theta)))

    angles = initial.copy()
    shapes = np.stack([footprints(i, a) for i, a in enumerate(angles)])
    for _ in range(2):
        for i in rng.permutation(len(anchors)):
            others = np.delete(shapes, i, axis=0)
            best, chosen = float("inf"), angles[i]
            for angle in initial[i]+np.arange(12)*(_TAU/12):
                delta = footprints(i, angle)[None, :, None, :]-others[:, None, :, :]
                delta -= 400*np.rint(delta/400)
                dist = np.sqrt(np.sum(delta*delta, axis=-1))
                overlap = np.maximum(0, radii[:, None]+radii[None, :]+1.8-dist)
                cost = np.sum(overlap**2)+.09*(1-np.cos(angle-initial[i]))
                if cost < best:
                    best, chosen = cost, angle
            angles[i] = chosen
            shapes[i] = footprints(i, chosen)
    return [(center, kind, angle) for (center, kind), angle in zip(anchors, angles)]


def _print_map(size, rng):
    working = max(256, 2*size)
    scale = working/400
    canvas = np.empty((working, working, 3), np.uint8)
    canvas[:] = _RED
    for n, (center, kind, angle) in enumerate(_layout(rng)):
        sprig = _sprig(0.86*scale, kind, angle, n, rng)
        x, y = np.rint((center % 400)*scale).astype(int)
        _stamp(canvas, sprig, x, y)
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def _cotton(size, seed, floral):
    metres, count = (.40, 560) if floral else (.08, 128)
    w, h = _dimensions(size, (metres, metres))
    rng, artist = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    paint = _print_map(w, artist) if floral else None
    shape = (count, count)
    slub_w = _random_field(rng, shape, (5.4, 0), "wrap")
    slub_f = _random_field(rng, shape, (0, 4.8), "wrap")
    width_w, crown_w, dye_w, tint_w = _yarn(rng, count)
    width_f, crown_f, dye_f, tint_f = _yarn(rng, count)
    if floral:
        warp = np.full(3, 248, np.float32)
        weft = np.full(3, 244, np.float32)
    else:
        warp = np.array([254, 201, 10], np.float32)
        weft = np.array([249, 194, 7], np.float32)
    # The yellow comes from the yarn. Its slubs affect width and relief.
    yarn_w = warp*(1+.32*(dye_w-1))+.37*tint_w
    yarn_f = weft*(1+.32*(dye_f-1))+.37*tint_f
    phase = rng.uniform(0, _TAU, 4).astype(np.float32)
    x = ((np.arange(w, dtype=np.float32)+.5)*(count/w))[None, :]
    bend = (.083*np.sin(_TAU*3*x/count+phase[0])
            +.041*np.sin(_TAU*8*x/count+phase[1]))
    colour = np.empty((h, w, 3), np.uint8)
    height = np.empty((h, w), np.float32)
    rough = np.empty_like(height)
    for row in range(0, h, 80):
        s = slice(row, min(h, row+80))
        y = ((np.arange(s.start, s.stop, dtype=np.float32)+.5)*(count/h))[:, None]
        xx = x+.097*np.sin(_TAU*2*y/count+phase[2])+.035*np.sin(_TAU*9*y/count+phase[3])
        yy = y+bend
        ix = np.floor(xx).astype(np.int32)
        iy = np.floor(yy).astype(np.int32)
        dx = xx-ix.astype(np.float32)-.5
        dy = yy-iy.astype(np.float32)-.5
        i, j = ix % count, iy % count
        j1 = (j+np.where(dy >= 0, 1, -1)) % count
        i1 = (i+np.where(dx >= 0, 1, -1)) % count
        sw = slub_w[j, i]*(1-np.abs(dy))+slub_w[j1, i]*np.abs(dy)
        sf = slub_f[j, i]*(1-np.abs(dx))+slub_f[j, i1]*np.abs(dx)
        sw = np.maximum(0, sw-.56)
        sf = np.maximum(0, sf-.56)
        sign = (1-2*((i+j) % 2)).astype(np.float32)
        zw = ((.52*crown_w[i]+.05*sw)*np.exp(-5.1*(dx/(width_w[i]+.13*sw))**2)
              +.132*sign*np.cos(np.pi*dy))
        zf = ((.52*crown_f[j]+.05*sf)*np.exp(-5.1*(dy/(width_f[j]+.13*sf))**2)
              -.132*sign*np.cos(np.pi*dx))
        top = np.maximum(zw, zf)
        mix = np.clip(.5+4.7*(zw-zf), 0, 1)
        grain = rng.standard_normal(top.shape, dtype=np.float32)
        cloth = yarn_f[j]+mix[..., None]*(yarn_w[i]-yarn_f[j])
        if floral:
            cloth = paint[s]*(.56+.44*cloth/246.)
            cloth *= (.950+.096*top+.0055*grain)[..., None]
        else:
            cloth *= (.952+.095*top+.0035*grain)[..., None]
        colour[s] = np.clip(cloth+.5, 0, 255).astype(np.uint8)
        height[s] = np.clip(.065+.87*top+.006*grain, 0, 1)
        rough[s] = np.clip(.846+.083*(.52-top)+.009*grain, 0, 1)
    return dict(color=colour, height=height, height_mm=.34 if floral else .45,
                rough=rough, metal=None, tile_m=[metres, metres])


def gunyu_floral2(size=2048, seed=7):
    return _cotton(size, seed, True)


def yellow_weave(size=2048, seed=7):
    return _cotton(size, seed, False)


def _field(rng, size, cells_x, cells_y):
    # Smooth value noise on a periodic lattice, sampled at texel centres.
    lattice = rng.standard_normal((cells_y, cells_x), dtype=np.float32)
    def coords(cells):
        x = (np.arange(size, dtype=np.float32)+.5)*(cells/size)
        i = np.floor(x).astype(np.int32)
        t = x-i.astype(np.float32)
        return i % cells, t*t*(3-2*t)
    ix, fx = coords(cells_x)
    iy, fy = coords(cells_y)
    jx = (ix+1) % cells_x
    result = np.empty((size, size), np.float32)
    for row in range(0, size, 128):
        s = slice(row, min(size, row+128))
        a = iy[s, None]
        b = (a+1) % cells_y
        lo = lattice[a, ix]+fx*(lattice[a, jx]-lattice[a, ix])
        hi = lattice[b, ix]+fx*(lattice[b, jx]-lattice[b, ix])
        result[s] = lo+fy[s, None]*(hi-lo)
    return result


def velvet_red2(size=2048, seed=7):
    size, _ = _dimensions(size, (.25, .25))
    rng = np.random.default_rng(seed)
    broad = _field(rng, size, 9, 7)
    streak = _field(rng, size, 128, 19)
    tufts = _field(rng, size, 360, 324)
    tips = _field(rng, size, 1312, 680)
    # Both long-scale terms together stay within 1.8 percent of base red.
    base = np.array([140, 14, 28], np.float32)
    colour = np.empty((size, size, 3), np.uint8)
    height = np.empty((size, size), np.float32)
    rough = np.empty_like(height)
    x = ((np.arange(size, dtype=np.float32)+.5)/size)[None, :]
    phase = rng.uniform(0, _TAU, 2)
    for row in range(0, size, 96):
        s = slice(row, min(size, row+96))
        y = ((np.arange(s.start, s.stop, dtype=np.float32)+.5)/size)[:, None]
        grain = rng.standard_normal(tufts[s].shape, dtype=np.float32)
        lay = np.tanh(streak[s])
        drift = .008*np.tanh(broad[s])+.010*lay
        ends = 360*x+.09*np.sin(_TAU*3*y+phase[0])+.085*lay
        picks = 324*y+.055*np.sin(_TAU*4*x+phase[1])
        backing = np.cos(_TAU*ends)*np.cos(_TAU*picks)
        tone = 1+drift+.022*tufts[s]+.033*tips[s]+.019*grain+.006*backing
        colour[s] = np.clip(base*tone[..., None]+.5, 0, 255).astype(np.uint8)
        height[s] = np.clip(.50+.057*tufts[s]+.071*tips[s]+.019*lay
                            +.026*grain+.021*backing, 0, 1)
        rough[s] = np.clip(.865+.019*lay+.021*tips[s]+.008*grain, .75, .95)
    return dict(color=colour, height=height, height_mm=.56, rough=rough,
                metal=None, tile_m=[.25, .25])


def skin_clay(size=2048, seed=7):
    size, _ = _dimensions(size, (.30, .30))
    rng = np.random.default_rng(seed)
    cloud = _field(rng, size, 11, 13)
    mineral = _field(rng, size, 810, 790)
    polish = _field(rng, size, 27, 38)
    colour = np.empty((size, size, 3), np.uint8)
    height = np.empty((size, size), np.float32)
    rough = np.empty_like(height)
    phase = rng.uniform(0, _TAU, 4)
    u = ((np.arange(size, dtype=np.float32)+.5)/size)[None, :]
    for row in range(0, size, 112):
        s = slice(row, min(size, row+112))
        v = ((np.arange(s.start, s.stop, dtype=np.float32)+.5)/size)[:, None]
        grain = rng.standard_normal(cloud[s].shape, dtype=np.float32)
        # Soft curved polishing strokes fade along their length.
        stroke = (_TAU*(13*u+71*v)+4.3*np.sin(_TAU*(3*u+v)+phase[0])
                  +2.1*np.sin(_TAU*(2*v-u)+phase[1]))
        fade = np.clip(.39+.28*polish[s], 0, 1)
        marks = (.5+.5*np.cos(stroke))**5*fade
        specks = np.clip((mineral[s]-1.31)*1.44, 0, 1)
        value = (235+.97*np.tanh(cloud[s])+.48*mineral[s]-.27*marks
                 -4.8*specks+.38*grain)
        neutral = np.clip(value+.5, 0, 255).astype(np.uint8)
        colour[s] = neutral[..., None]
        height[s] = np.clip(.50+.067*np.tanh(cloud[s])+.046*mineral[s]
                            -.078*marks-.047*specks+.010*grain, 0, 1)
        rough[s] = np.clip(.577+.012*np.tanh(cloud[s])-.038*marks
                           +.009*mineral[s]+.006*grain, .50, .65)
    return dict(color=colour, height=height, height_mm=.085, rough=rough,
                metal=None, tile_m=[.30, .30])


TEXTURES = {fn.__name__: fn for fn in (gunyu_floral2, velvet_red2,
                                        yellow_weave, skin_clay)}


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
    manifest = (json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest_path.exists() else {})
    panels = []
    for name in selected:
        data = TEXTURES[name](size=2048 if size is None else size)
        normals = _normals(data, False)
        for key in ("color", "normal", "rough", "metal"):
            pixels = normals if key == "normal" else data[key]
            if pixels is None:
                continue
            if pixels.dtype != np.uint8:
                pixels = np.rint(255*pixels).astype(np.uint8)
            Image.fromarray(pixels).save(out/f"{name}_{key}.png", compress_level=2)
        manifest[name] = {"tile_m": data["tile_m"], "height_mm": data["height_mm"],
                          "wrap_u": True, "wrap_v": True}
        if sheet is not None:
            panels.append(_preview(data, normals))
        del data, normals, pixels
    manifest_path.write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    if panels:
        cols = min(2, len(panels))
        page = Image.new("RGB", (544*cols, 272*((len(panels)+cols-1)//cols)), (34, 32, 31))
        for i, panel in enumerate(panels):
            page.paste(panel, (8+544*(i % cols), 8+272*(i//cols)))
        path = Path(sheet)
        path.parent.mkdir(parents=True, exist_ok=True)
        page.save(path, quality=94)


def save_all(outdir, names=None, size=None):
    """Save the requested maps and update their entries in textures.json."""
    _export(outdir, names, size, None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outdir")
    parser.add_argument("names", nargs="*", metavar="name")
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--sheet", metavar="sheet.jpg")
    args = parser.parse_args()
    _export(args.outdir, args.names or None, args.size, args.sheet)
