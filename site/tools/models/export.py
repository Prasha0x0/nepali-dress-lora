"""Blender: open build/<id>.blend, write the plain GLB files, the points file and the part table."""
from common import *
import json
import materials as MT
import catalog as CT

KEY = args()[0]
MT.skin(KEY)
OUT = os.path.join(WORK, "build")
TEX = os.path.join(WORK, "tex")
# share of triangles to keep: desktop, lite
KEEP = {"mannequin": (0.42, 0.09), "slippers": (0.6, 0.2), "hair": (1.0, 0.38), "locket": (1.0, 0.5)}
LITE_DEFAULT = 0.30


def g2(p):
    return [round(float(p[0]), 4), round(float(p[2]), 4), round(float(-p[1]), 4)]


def image(path, cache={}):
    if path not in cache:
        im = bpy.data.images.load(path, check_existing=True)
        w, h = im.size
        a = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(a)
        cache[path] = a.reshape(h, w, 4)
    return cache[path]


def lin2srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def srgb2lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def write_glb(objs, path, ratio):
    tmp = []
    for o in objs:
        r = ratio(o.name)
        if r < 0.999:
            m = o.modifiers.new("dec", "DECIMATE")
            m.ratio = r
            m.use_collapse_triangulate = True
            tmp.append((o, m))
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_apply=True, export_yup=True, export_normals=True,
                              export_texcoords=True, export_vertex_color="ACTIVE", export_all_vertex_colors=False, export_materials="EXPORT", export_image_format="NONE",
                              export_animations=False, export_morph=False, export_skins=False, export_cameras=False, export_lights=False)
    for o, m in tmp:
        o.modifiers.remove(m)


def points(objs, n, path):
    R = np.random.default_rng(1)
    P, Nn, C, I, Wt = [], [], [], [], []
    info = []
    for k, o in enumerate(objs):
        me = o.data
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        lt = np.empty(nt * 3, np.int32)
        me.loop_triangles.foreach_get("loops", lt)
        vt = np.empty(nt * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", vt)
        mi = np.empty(nt, np.int32)
        me.loop_triangles.foreach_get("material_index", mi)
        v = co(o)
        a, b, c = v[vt.reshape(-1, 3)].transpose(1, 0, 2)
        ar = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        info.append((o, lt.reshape(-1, 3), vt.reshape(-1, 3), mi, v, ar))
    vis = {"mannequin": 0.45}
    share = np.array([x[5].sum() * vis.get(x[0].name, 1.0) for x in info])
    share = share ** 0.8
    cnt = np.maximum((share / share.sum() * n).astype(int), 250)
    cnt[np.argmax(cnt)] += n - cnt.sum()
    for k, (o, lt, vt, mi, v, ar) in enumerate(info):
        m = cnt[k]
        # points that are covered by cloth are useless: use the ambient occlusion as a visibility weight
        col = np.empty(len(v) * 4, np.float32)
        o.data.color_attributes["Col"].data.foreach_get("color", col)
        ao = col.reshape(-1, 4)[:, 0]
        w = ar * np.clip((ao[vt].mean(1) - 0.2) / 0.5, 0.02, 1) ** 2
        t = R.choice(len(ar), m, p=w / w.sum())
        r1, r2 = np.sqrt(R.random(m)), R.random(m)
        B = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
        p = (v[vt[t]] * B[:, :, None]).sum(1)
        nn = np.cross(v[vt[t, 1]] - v[vt[t, 0]], v[vt[t, 2]] - v[vt[t, 0]])
        nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
        uv = np.empty(len(o.data.loops) * 2, np.float32)
        if o.data.uv_layers:
            o.data.uv_layers[0].data.foreach_get("uv", uv)
        uv = (uv.reshape(-1, 2)[lt[t]] * B[:, :, None]).sum(1)
        c = np.zeros((m, 3))
        for j, mm in enumerate(o.data.materials):
            s = MT.MATS[mm.name]
            q = mi[t] == j
            if not q.any():
                continue
            base = np.array(s.get("color", s.get("tint", (1, 1, 1))))
            if "tex" in s:
                im = image(os.path.join(TEX, s["tex"] + "_color.png"))
                h, wd = im.shape[:2]
                x = (uv[q] % 1.0)
                base = base * srgb2lin(im[np.minimum((x[:, 1] * h).astype(int), h - 1), np.minimum((x[:, 0] * wd).astype(int), wd - 1), :3])
            c[q] = base
        c *= (ao[vt[t]] * B).sum(1)[:, None]
        P.append(p)
        Nn.append(nn)
        C.append(lin2srgb(c))
        I.append(np.full(m, k))
    P, Nn, C, I = map(np.concatenate, (P, Nn, C, I))
    P = np.c_[P[:, 0], P[:, 2], -P[:, 1]]
    Nn = np.c_[Nn[:, 0], Nn[:, 2], -Nn[:, 1]]
    o = R.permutation(len(P))
    P, Nn, C, I = P[o], Nn[o], C[o], I[o]
    lo, hi = P.min(0), P.max(0)
    rec = np.zeros(len(P), dtype=[("p", "<u2", 3), ("c", "u1", 3), ("i", "u1"), ("n", "i1", 2)])
    rec["p"] = np.round((P - lo) / (hi - lo) * 65535)
    rec["c"] = np.round(C * 255)
    rec["i"] = I
    rec["n"] = np.round(Nn[:, :2] * 127)
    rec.tofile(path)
    return dict(pointsCount=len(P), pointsBounds=dict(min=[round(float(x), 5) for x in lo], max=[round(float(x), 5) for x in hi]), pointsParts=[x[0].name for x in info])


def main():
    bpy.ops.wm.open_mainfile(filepath=os.path.join(OUT, KEY + ".blend"))
    MT.flush(bpy.data.objects["mannequin"])
    order = [k for k in CT.PARTS[KEY] if k in bpy.data.objects]
    miss = [o.name for o in bpy.data.objects if o.type == "MESH" and o.name not in CT.PARTS[KEY]]
    print("order", order, "not in the catalog:", miss)
    lost = [k for k in CT.PARTS[KEY] if k not in order or not len(bpy.data.objects[k].data.polygons)]
    if lost:
        raise RuntimeError(f"{KEY}: parts of the catalog that are not in the Blender file, or that are empty: {lost}")
    objs = [bpy.data.objects[k] for k in order]
    write_glb(objs, os.path.join(OUT, KEY + ".raw.glb"), lambda n: KEEP.get(n, (1, 1))[0])
    write_glb(objs, os.path.join(OUT, KEY + "-lite.raw.glb"), lambda n: KEEP.get(n, (1, CT.LITE.get(n, LITE_DEFAULT)))[1])
    pinfo = points(objs, 60000, os.path.join(OUT, KEY + "-points.bin"))
    allv = np.concatenate([co(o) for o in objs])
    lo, hi = allv.min(0), allv.max(0)
    parts = []
    for o in objs:
        c = CT.PARTS[KEY][o.name]
        v = co(o)
        tgt = np.array(c["at"]) if "at" in c else (v.min(0) + v.max(0)) / 2 + np.array([0, -0.3, 0])
        out = np.array(c.get("view", (0, -1, 0)), float)
        s = np.linalg.norm((v - tgt) * (1, 0.35, 1), axis=1) - 0.25 * (v @ out)
        h = v[np.argmin(s)] + out * 0.004
        parts.append(dict(id=o.name, node=o.name, kind=c["kind"], en=c["en"], ne=c["ne"], roman=c["ro"], sentence=c["text"], hotspot=g2(h), explode=g2(c["ex"]),
                          view=dict(azimuth=round(math.atan2(out[0], -out[1]), 3), distance=c.get("dist", 1.3)),
                          bounds=dict(min=g2([v[:, 0].min(), v[:, 1].max(), v[:, 2].min()]), max=g2([v[:, 0].max(), v[:, 1].min(), v[:, 2].max()]))))
    m = CT.MODELS[KEY]
    zc = float((lo[2] + hi[2]) / 2)
    js = dict(id=KEY, **m, height=round(float(hi[2]), 3), bounds=dict(min=g2([lo[0], hi[1], lo[2]]), max=g2([hi[0], lo[1], hi[2]])),
              orbit=dict(target=[0, round(zc, 3), 0], distance=3.4, azimuth=-0.32, polar=1.47, minDistance=0.55, maxDistance=4.8, fov=32), **pinfo, parts=parts)
    json.dump(js, open(os.path.join(OUT, KEY + ".parts.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
    MT.dump(os.path.join(OUT, KEY + ".materials.json"))


main()
