"""Woven silk and brocade materials for Cycles and three.js.

Image row 0 is v=1 (top). For a strip, v=1 is the hem edge and is the
first image row. All four materials in this module wrap along u and v.
The corner cloth is square. The garment mesh supplies its triangular cut.

Warp follows v. Each chart square is one warp end by one weft pick.
Color is sRGB. Roughness and metalness are linear. The normal maps use
OpenGL tangent space. Tile dimensions are in metres and relief is in mm.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from textures_b import (
    _axis, _byte, _circle, _cloud, _curve, _fill, _line, _normal,
    _png, _sheet_tile, _stamp, _unit,
)


TAU = 2.0 * np.pi
TILE = {
    "brocade_blue": .24,
    "brocade_magenta": .24,
    "silk_cream": .16,
    "apron_corner": .12,
}

# Chart inks are ground, gold, jade, coral, blue, and pale gold.
PALETTE = np.array([
    (0, 0, 0), (202, 166, 86), (73, 133, 106), (187, 77, 69),
    (51, 82, 143), (227, 196, 125),
], np.float32)

# Warp and weft use separate dye baths.
GROUND = {
    "brocade_blue": ((28, 50, 144), (38, 66, 130)),
    "brocade_magenta": ((183, 24, 102), (163, 37, 89)),
    "silk_cream": ((245, 239, 229), (237, 231, 215)),
    "apron_corner": ((185, 143, 68), (209, 172, 94)),
}


def _turn(points, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray(points) @ np.array([[c, s], [-s, c]])


def _medallion(chrysanthemum):
    img = np.zeros((256, 256), np.uint8)
    a = np.linspace(0, TAU, 385)
    lobes = 16 if chrysanthemum else 12
    rim = .925 + .038*np.cos(lobes*a)
    for radius, ink, width in ((rim, 1, 7), (rim-.070, 5, 4)):
        _line(img, np.column_stack((radius*np.cos(a), radius*np.sin(a))),
              ink, width, True)
    _circle(img, 0, 0, .775, 1, 4)

    if chrysanthemum:
        # Eight long ray petals curl in the same direction.
        outer = _curve([
            (-.045, .115), (-.25, .29), (-.21, .61), (.105, .751),
            (.010, .58), (.205, .37), (.058, .15),
            (.035, .11), (.006, .10), (-.045, .115),
        ])
        vein = _curve([(-.017, .23), (-.10, .38), (-.055, .55), (.057, .66)])
        for k in range(8):
            angle = k*TAU/8
            p = _turn(outer, angle)
            _fill(img, p, 1)
            _line(img, p, 5, 4, True)
            _line(img, _turn(vein, angle), 0, 6)
            x, y = _turn([0, .52], angle+TAU/16)
            _circle(img, x, y, .039, 2 if k % 2 == 0 else 1)
        _circle(img, 0, 0, .213, 5)
        _circle(img, 0, 0, .154, 3)
    else:
        # Broad pointed lotus petals enclose a second gold whorl.
        outer = _curve([
            (0, .13), (-.13, .21), (-.265, .48), (-.12, .62),
            (-.068, .67), (-.025, .69), (0, .756),
            (.025, .69), (.068, .67), (.12, .62),
            (.265, .48), (.13, .21), (0, .13),
        ])
        inner = _curve([(0, .14), (-.15, .26), (-.102, .36), (0, .47),
                        (.102, .36), (.15, .26), (0, .14)])
        for k in range(6):
            angle = k*TAU/6
            p = _turn(outer, angle)
            _fill(img, p, 0)
            _line(img, p, 1, 8, True)
            _line(img, _turn([(0, .36), (0, .59)], angle), 5, 5)
        for k in range(6):
            p = _turn(inner, (k+.5)*TAU/6)
            _fill(img, p, 2 if k % 2 == 0 else 1)
            _line(img, p, 5, 4, True)
        _circle(img, 0, 0, .180, 1)
        _circle(img, 0, 0, .116, 3)
    _circle(img, 0, 0, .052, 5)
    return img


def _sprig():
    img = np.zeros((256, 256), np.uint8)
    _line(img, _curve([(-.78, .78), (-.48, .45), (.27, .04), (.51, -.74)]),
          1, 10)
    for x, y, side in ((-.44, .47, -1), (-.16, .25, 1), (.10, -.02, -1)):
        leaf = _curve([(0, 0), (.22, .04), (.42, -.07), (.54, -.30),
                       (.23, -.36), (.06, -.22), (0, 0)])
        p = leaf*[side, 1]+[x, y]
        _fill(img, p, 1)
    _circle(img, .50, -.72, .118, 5)
    return img


def _corner_flower():
    img = np.zeros((256, 256), np.uint8)
    petal = _curve([(0, .07), (-.26, .16), (-.38, .51), (-.16, .73),
                    (-.05, .85), (.22, .76), (.26, .55),
                    (.29, .31), (.12, .14), (0, .07)])
    for k in range(5):
        angle = TAU*k/5
        p = _turn(petal, angle)
        _fill(img, p, 3)
        _line(img, _turn([(0, .31), (.01, .56)], angle), 5, 6)
    _circle(img, 0, 0, .223, 1)
    _circle(img, 0, 0, .118, 4)
    return img


def _chart(name, n):
    # Work in millimetres to keep the stamp circles round.
    side = TILE[name]*1000
    x = (_axis(n)*side)[None, :]
    y = (_axis(n)*side)[:, None]
    if name.startswith("brocade_"):
        # Four columns with centres displaced by half a row at each step.
        col = np.floor(x/60)
        dx = x % 60 - 30
        dy = (y + 40*col) % 80 - 40
        med = _stamp(_medallion(name == "brocade_magenta"), dx, dy, 30.4, 30.4)
        cloud_stamp = _cloud()
        cloud_stamp[cloud_stamp == 2] = 0
        cloud = _stamp(cloud_stamp, dx, (dy % 80)-40, 13.5, 9.1)
        # Sprigs occupy the small gaps between neighbouring columns.
        edge = np.floor((x+30)/60)
        ex = (x+30) % 60 - 30
        ey = (y + edge*40) % 40 - 20
        sprig = _stamp(_sprig(), ex*np.where(edge % 2, -1, 1), ey, 7.1, 7.1)
        return np.where(med, med, np.where(cloud, cloud, sprig)).astype(np.uint8)

    if name == "silk_cream":
        col = np.floor(x/40)
        dx = x % 40 - 20
        dy = (y + col*20) % 40 - 20
        cloud = _cloud()
        main = _stamp(cloud, dx, dy, 16.7, 12.6)
        satellite = _stamp(cloud, -((dx % 40)-20), (dy % 40)-20, 8.2, 6.4)
        return np.where(main, main, satellite).astype(np.uint8)

    # A flowering vine repeats across the uncut corner yardage.
    pitch = 30
    col = np.floor(x/pitch)
    dx = x % pitch - pitch/2
    dy = (y + col*15) % pitch - pitch/2
    t = TAU*x/pitch
    vine_y = (y - 5.3*np.sin(t) + 7.5) % 15 - 7.5
    chart = np.where(np.abs(vine_y)<.65, 2, 0).astype(np.uint8)
    for offset, sign in ((.24, 1), (.73, -1)):
        lx = (x - pitch*offset + 15) % pitch - 15
        ly = (y - 5.3*np.sin(TAU*offset) + 7.5) % 15 - 7.5
        leaf = ((lx/4.5)**2 + ((ly-sign*.48*lx)/1.85)**2) < 1
        chart[leaf] = 2
    flower = _corner_flower()
    big = _stamp(flower, dx, dy, 8.6, 8.6)
    small = _stamp(flower, (dx % pitch)-15, (dy % pitch)-15, 5.6, 5.6)
    small = np.where(small == 3, np.where(col % 2, 4, 2), small)
    return np.where(big, big, np.where(small, small, chart)).astype(np.uint8)


def _yarns(n, base, rng, cream):
    # Each yarn keeps its colour, diameter and twist around the tile.
    variation = .012 if cream else .046
    bath = rng.uniform(1-variation, 1+variation, (n, 1))
    hue = rng.uniform(.989, 1.011, (n, 3))
    color = (np.asarray(base)*bath*hue).astype(np.float32)
    width = rng.uniform(.91, 1.08, n).astype(np.float32)
    crown = rng.uniform(.94, 1.065, n).astype(np.float32)
    phase = rng.uniform(0, TAU, n).astype(np.float32)
    return color, width, crown, phase


def _render(name, size, seed):
    size = int(size)
    if size < 1:
        raise ValueError("size must be positive")
    length = TILE[name]
    # Eight ends complete one satin repeat. Pitch is about 0.54 mm.
    n = max(8, 8*round(length/.00054/8))
    chart = _chart(name, n)
    cream = name == "silk_cream"
    corner = name == "apron_corner"
    rng = np.random.default_rng(seed)
    warp, weft = GROUND[name]
    warp, wx, ax, px = _yarns(n, warp, rng, cream)
    weft, wy, ay, py = _yarns(n, weft, rng, cream)
    float_tone = rng.uniform(.957, 1.045, n).astype(np.float32)
    phase = rng.uniform(0, TAU, 5)
    rgb = np.empty((size, size, 3), np.uint8)
    ht = np.empty((size, size), np.float32)
    rough = np.empty_like(ht)
    metal = None if cream else np.empty_like(ht)
    u = _axis(size)[None, :]
    sample_gain = min(1., size/(n*5))
    for start in range(0, size, 96):
        stop = min(size, start+96)
        v = ((np.arange(start, stop, dtype=np.float32)+.5)/size)[:, None]
        a = (u*n + .082*np.sin(TAU*(2*u+3*v)+phase[0])
             + .032*np.sin(TAU*(u-9*v)+phase[1]))
        b = (v*n + .087*np.sin(TAU*(4*u-v)+phase[2])
             + .025*np.sin(TAU*(11*u+v)+phase[3]))
        ai, bj = np.floor(a).astype(np.int32), np.floor(b).astype(np.int32)
        i, j = ai % n, bj % n
        fx = (2*(a-ai)-1).astype(np.float32)
        fy = (2*(b-bj)-1).astype(np.float32)
        sx = np.maximum(0, np.cos(px[i]+TAU*4*v))**14
        sy = np.maximum(0, np.cos(py[j]+TAU*5*u))**14
        cx = np.maximum(0, 1-(fx/(wx[i]+.084*sx))**2)**.65
        cy = np.maximum(0, 1-(fy/(wy[j]+.094*sy))**2)**.65

        ink = chart[j, i]
        bind = (i-3*j) % 8
        warp_up = bind != 0
        if cream:
            # Cloud outlines reverse the satin. The interior is a short twill.
            warp_up = np.where(ink == 1, bind == 0,
                               np.where(ink == 2, ((i-j) % 4)<2, warp_up))
        if corner:
            warp_up = bind == 0
        crimp = np.where(warp_up, .181, -.181).astype(np.float32)
        hx = .105 + cx*(.36*ax[i]+.027*sx+crimp*cy)
        hy = .105 + cy*(.36*ay[j]+.035*sy-crimp*cx)
        top = np.maximum(hx, hy)
        warp_vis = _unit(.5+7.1*(hx-hy))
        color = weft[j]+warp_vis[..., None]*(warp[i]-weft[j])
        float_vis = np.zeros_like(top)
        if not cream:
            # Short tie-downs expose the warp between rows of laid gold.
            ties = ((i+3*j) % 8) == 2
            laid = .215 + cy*(.575+.044*sy)-.41*ties*cx
            float_vis = _unit(.5+9*(laid-top))*(ink != 0)
            top += np.maximum(laid-top, 0)*(ink != 0)
            extra = PALETTE[ink]*float_tone[j, None]
            color += float_vis[..., None]*(extra-color)
        warp_vis *= 1-float_vis
        twist = sample_gain*(
            warp_vis*np.sin(TAU*(2*a+b*.25)+phase[1]) +
            (1-warp_vis)*np.sin(TAU*(2*b-a*.25)+phase[3]))
        bath = (.54*np.cos(TAU*(u+2*v)+phase[4]) +
                .46*np.cos(TAU*(3*u-v)+phase[0]))
        # Pale silk has little headroom in sRGB.
        if cream:
            light = .969+.058*top+.008*bath+.009*twist
        else:
            light = .904+.163*top+.022*bath+.022*twist
        rgb[start:stop] = _byte(color*light[..., None])
        ht[start:stop] = _unit(top+.012*twist)
        r = .443-.031*warp_vis+.019*twist+.012*bath
        if cream:
            r += .019*(ink == 2)
        else:
            gold = (ink == 1) | (ink == 5)
            m = .70*float_vis*gold
            if corner:
                ground_gold = (1-float_vis)*(1-_unit(.5+7.1*(hx-hy)))
                m += .54*ground_gold
                r -= .071*ground_gold
            metal[start:stop] = _unit(m)
            r += float_vis*np.where(gold, -.093, .015)
        rough[start:stop] = _unit(r)
    return {"color": rgb, "height": ht, "height_mm": .32 if cream else .53,
            "rough": rough, "metal": metal, "tile_m": [length, length]}


def brocade_blue(size=2048, seed=7):
    return _render("brocade_blue", size, seed)


def brocade_magenta(size=2048, seed=7):
    return _render("brocade_magenta", size, seed)


def silk_cream(size=2048, seed=7):
    return _render("silk_cream", size, seed)


def apron_corner(size=2048, seed=7):
    return _render("apron_corner", size, seed)


TEXTURES = {fn.__name__: fn for fn in
            (brocade_blue, brocade_magenta, silk_cream, apron_corner)}


def _save(outdir, names, size, sheet):
    selected = list(TEXTURES) if names is None else (
        [names] if isinstance(names, str) else list(names))
    unknown = set(selected)-TEXTURES.keys()
    if unknown:
        raise ValueError("Unknown textures: "+", ".join(sorted(unknown)))
    folder = Path(outdir)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder/"textures.json"
    meta = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    thumbs = []
    for name in selected:
        tex = TEXTURES[name](size=2048 if size is None else size)
        normals = _normal(name, tex)
        _png(folder/f"{name}_color.png", tex["color"])
        _png(folder/f"{name}_normal.png", normals)
        _png(folder/f"{name}_rough.png", _byte(255*tex["rough"]))
        if tex["metal"] is not None:
            _png(folder/f"{name}_metal.png", _byte(255*tex["metal"]))
        meta[name] = {"tile_m": tex["tile_m"], "height_mm": tex["height_mm"],
                      "wrap_u": True, "wrap_v": True}
        if sheet:
            thumbs.append(_sheet_tile(tex["color"], normals))
        del tex, normals
    manifest.write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    if thumbs:
        w, h = thumbs[0].size
        cols = min(2, len(thumbs))
        rows = (len(thumbs)+cols-1)//cols
        page = Image.new("RGB", (cols*(w+8)-8, rows*(h+8)-8), (26, 25, 24))
        for k, thumb in enumerate(thumbs):
            page.paste(thumb, ((k % cols)*(w+8), (k//cols)*(h+8)))
        dest = Path(sheet)
        dest.parent.mkdir(parents=True, exist_ok=True)
        page.save(dest, quality=93)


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
