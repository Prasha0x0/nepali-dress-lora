"""One material table for Cycles and for the GLB packer. tex: set name, tile: metres, size: texture px in the desktop GLB."""
import json
import os

T = lambda s, tile, size=1024, **k: dict(tex=s, tile=tile, size=size, **k)
MATS = {
    # sculpture
    "clay": dict(color=(0.66, 0.34, 0.22), rough=0.66, spec=0.45, sheen=(0.22, 0.10, 0.07), sheen_r=0.45, sss=0.12),
    "linen": dict(color=(0.62, 0.55, 0.45), rough=0.85),
    "lash": dict(color=(0.020, 0.010, 0.008), rough=0.6),
    "brow": dict(color=(0.050, 0.024, 0.016), rough=0.7),
    "hair": T("b/hair", (0.05, 0.12), 512, rough=0.50, flat_rough=True, tint=(0.62, 0.55, 0.52)),
    # haku patasi
    "haku_ground": T("a/haku_ground", (0.08, 0.08), 1024, tint=(0.42, 0.40, 0.42), sheen=(0.09, 0.09, 0.11), sheen_r=0.5),
    "haku_border": T("a2/haku_border", (0.16, 0.12), 1024, sheen=(0.45, 0.10, 0.10), sheen_r=0.5),
    "haku_blouse": T("a2/haku_blouse", (0.16, 0.16), 1024, tint=(0.55, 0.53, 0.55), sheen=(0.08, 0.08, 0.08), sheen_r=0.6),
    "white_cotton": T("a/white_cotton", (0.08, 0.08), 1024, sheen=(0.4, 0.38, 0.34), sheen_r=0.6),
    "ga_border": T("a2/haku_border", (0.16, 0.12), 1024, share="haku_border", sheen=(0.45, 0.10, 0.10), sheen_r=0.5),
    # gunyu cholo
    "velvet_red": T("a3/velvet_red2", (0.25, 0.25), 1024, tint=(0.80, 0.60, 0.65), sheen=(0.85, 0.10, 0.14), sheen_r=0.30),
    "gunyu_floral": T("a3/gunyu_floral2", (0.40, 0.40), 2048, sheen=(0.3, 0.08, 0.08), sheen_r=0.5),
    "gunyu_hem": T("a2/gunyu_hem", (0.20, 0.06), 1024, sheen=(0.1, 0.2, 0.1), sheen_r=0.5),
    "patuka_yellow": T("a3/yellow_weave", (0.08, 0.08), 1024, sheen=(0.5, 0.4, 0.1), sheen_r=0.5),
    "dhaka_red": T("a/dhaka_red", (0.24, 0.24), 1024, sheen=(0.3, 0.28, 0.25), sheen_r=0.6),
    # bakkhu
    "brocade_blue": T("b2/brocade_blue", (0.195, 0.195), 1536, rough_add=0.15, nscale=0.6, sheen=(0.06, 0.10, 0.30), sheen_r=0.45),
    "silk_cream": T("b2/silk_cream", (0.16, 0.16), 1024, rough_add=0.15, sheen=(0.25, 0.23, 0.2), sheen_r=0.35),
    "pangden": T("b/pangden", (0.66, 0.78), 1536, sheen=(0.3, 0.3, 0.3), sheen_r=0.6),
    "apron_corner": T("b2/apron_corner", (0.12, 0.12), 512),
    "bakkhu_trim": T("b/bakkhu_trim", (0.12, 0.04), 512),
    "zari": T("b/brocade_gold", (0.07, 0.07), 512),
    # trims
    "gold_piping": dict(color=(0.75, 0.47, 0.13), rough=0.42, metal=0.85),
    "red_piping": dict(color=(0.42, 0.015, 0.03), rough=0.7),
    "sole": dict(color=(0.12, 0.06, 0.035), rough=0.7),
    "leather_red": dict(color=(0.20, 0.006, 0.013), rough=0.62, sheen=(0.35, 0.03, 0.04), sheen_r=0.35),
    "felt_dark": dict(color=(0.05, 0.03, 0.035), rough=0.9, sheen=(0.3, 0.2, 0.2), sheen_r=0.6),
    # ornaments
    "gold": dict(color=(0.95, 0.60, 0.19), rough=0.24, metal=1.0, normal="b/repousse_gold", tile=(0.05, 0.05), size=512, nscale=0.35),
    "gold_dark": dict(color=(0.50, 0.26, 0.06), rough=0.45, metal=1.0),
    "silver": dict(color=(0.80, 0.79, 0.76), rough=0.28, metal=1.0),
    "silver_dark": dict(color=(0.30, 0.29, 0.28), rough=0.5, metal=1.0),
    "coral": dict(color=(0.62, 0.035, 0.022), rough=0.26, cc=0.5),
    "turquoise": dict(tex="b/turquoise", tile=(1, 1), uvmode="bead", size=256, rough=0.35, cc=0.3),
    "amber": dict(color=(0.72, 0.26, 0.03), rough=0.22, cc=0.5),
    "dzi": dict(tex="b/dzi", tile=(1, 1), uvmode="bead", size=256, rough=0.25, cc=0.5),
    "pearl": dict(color=(0.86, 0.81, 0.73), rough=0.24, cc=0.5),
    "glass_green": T("c/beads", (1, 1), 256, tint=(0.012, 0.26, 0.06), cc=0.5),
    "glass_yellow": T("c/beads", (1, 1), 256, tint=(0.92, 0.58, 0.015), cc=0.5),
    "glass_red": dict(color=(0.42, 0.008, 0.012), rough=0.12, cc=0.6),
    "ruby": dict(color=(0.38, 0.0, 0.015), rough=0.08, cc=0.8),
    "thread_red": dict(color=(0.55, 0.012, 0.025), rough=0.8, sheen=(0.7, 0.1, 0.1), sheen_r=0.5),
    "thread_black": dict(color=(0.02, 0.018, 0.018), rough=0.8),
    "tika_red": dict(color=(0.5, 0.0, 0.01), rough=0.8),
}


# Medians in the reference photos, linear: lit cheek, then hand (number of photos). The photos are not in this repository.
#   haku-patasi  0.871 0.451 0.323 (104)   0.723 0.323 0.220 (52)
#   gunyu-cholo  0.651 0.342 0.242 (118)   0.662 0.331 0.200 (66)
#   bakkhu       0.710 0.371 0.234 (110)   0.644 0.328 0.188 (53)
# Skin of each figure, linear. Mean of the median cheek and the median hand in the reference photos of the same dress
# (middle band of the luminance, no shadow, no highlight). The Haku Patasi photos have warm light and gave a pink skin,
# so this figure has the hue of the other two and a luminance of 0.44 (median of its photos: 0.40 hand, 0.53 cheek).
SKIN = {"haku-patasi": (0.729, 0.375, 0.236), "gunyu-cholo": (0.657, 0.337, 0.221), "bakkhu": (0.677, 0.350, 0.211)}


def skin(key):
    MATS["clay"]["color"] = SKIN[key]


def flush(o):
    """A little more warmth on lips, cheeks, nose tip and ears. Only green and blue of the vertex colour change, so the point cloud stays the same."""
    import numpy as np
    v = np.empty(len(o.data.vertices) * 3, np.float32)
    o.data.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3)
    Hi = np.linalg.inv(np.array(o["H"]).reshape(4, 4))  # back to the head at rest
    x, y, z = (np.c_[v, np.ones(len(v))] @ Hi.T)[:, :3].T
    a = o.data.color_attributes["Col"].data
    c = np.empty(len(a) * 4, np.float32)
    a.foreach_get("color", c)
    c = c.reshape(-1, 4)
    g = lambda dx, dz, sx, sz: np.exp(-(dx / sx) ** 2 - (dz / sz) ** 2)
    front = np.clip((-0.075 - y) / 0.03, 0, 1)
    ZL = 1.4672  # line of the mouth, see body.py
    lip = np.clip(1.10 * np.exp(-(np.abs(x) / 0.0200) ** 4 - ((z - ZL - 2.2 * x ** 2) / (0.0080 * np.sqrt(np.clip(1 - (x / 0.024) ** 2, 0.04, 1)))) ** 4), 0, 1) * (y < -0.118)
    cheek = (g(np.abs(x) - 0.040, z - ZL - 0.034, 0.021, 0.019) + 0.6 * g(x, z - ZL - 0.034, 0.011, 0.010)) * front
    ear = np.clip((np.abs(x) - 0.066) / 0.008, 0, 1) * (np.abs(z - ZL - 0.045) < 0.045)
    k = np.clip(0.17 * lip + 0.09 * cheek + 0.08 * ear, 0, 0.22)
    c[:, 1] *= 1 - k
    c[:, 2] *= 1 - 0.85 * k
    a.foreach_set("color", c.ravel())


def dump(path):
    json.dump(MATS, open(path, "w"), indent=1)


def cycles(names, texroot):
    """Fill the Blender materials with the same look that the GLB has."""
    import bpy
    for n in names:
        m = bpy.data.materials.get(n) or bpy.data.materials.new(n)
        s = MATS[n]
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        b = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(b.outputs[0], out.inputs[0])
        b.inputs["Roughness"].default_value = s.get("rough", 0.8)
        b.inputs["Metallic"].default_value = s.get("metal", 0.0)
        b.inputs["Coat Weight"].default_value = s.get("cc", 0.0)
        b.inputs["Coat Roughness"].default_value = 0.08
        if "sss" in s:
            b.inputs["Subsurface Weight"].default_value = s["sss"]
            b.inputs["Subsurface Radius"].default_value = (0.010, 0.0035, 0.002)
            b.inputs["Subsurface Scale"].default_value = 1.0
        if "sheen" in s:
            b.inputs["Sheen Weight"].default_value = 0.5
            b.inputs["Sheen Tint"].default_value = (*s["sheen"], 1)
            b.inputs["Sheen Roughness"].default_value = s.get("sheen_r", 0.5)
        col = nt.nodes.new("ShaderNodeRGB")
        col.outputs[0].default_value = (*s.get("color", s.get("tint", (1, 1, 1))), 1)
        base = col.outputs[0]

        def img(kind, data):
            p = os.path.join(texroot, s["tex"] + f"_{kind}.png") if "tex" in s else os.path.join(texroot, s["normal"] + f"_{kind}.png")
            if not os.path.exists(p):
                return None
            t = nt.nodes.new("ShaderNodeTexImage")
            t.image = bpy.data.images.load(p, check_existing=True)
            if data:
                t.image.colorspace_settings.name = "Non-Color"
            return t

        def mul(a, c):
            x = nt.nodes.new("ShaderNodeMix")
            x.data_type = "RGBA"
            x.blend_type = "MULTIPLY"
            x.inputs[0].default_value = 1
            nt.links.new(a, x.inputs[6])
            nt.links.new(c, x.inputs[7])
            return x.outputs[2]
        if "tex" in s:
            t = img("color", False)
            base = mul(base, t.outputs[0])
            r = img("rough", True)
            if r and not s.get("flat_rough"):
                ad = nt.nodes.new("ShaderNodeMath")
                ad.inputs[1].default_value = s.get("rough_add", 0.0)
                ad.use_clamp = True
                nt.links.new(r.outputs[0], ad.inputs[0])
                nt.links.new(ad.outputs[0], b.inputs["Roughness"])
            me = img("metal", True)
            if me:
                nt.links.new(me.outputs[0], b.inputs["Metallic"])
        if "tex" in s or "normal" in s:
            nn = img("normal", True)
            if nn:
                nm = nt.nodes.new("ShaderNodeNormalMap")
                nm.inputs[0].default_value = s.get("nscale", 1.0)
                nt.links.new(nn.outputs[0], nm.inputs[1])
                nt.links.new(nm.outputs[0], b.inputs["Normal"])
        ao = nt.nodes.new("ShaderNodeVertexColor")
        ao.layer_name = "Col"
        base = mul(base, ao.outputs[0])
        nt.links.new(base, b.inputs["Base Color"])
