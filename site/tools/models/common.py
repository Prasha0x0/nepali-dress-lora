"""Shared Blender helpers. Blender axes: Z up, the figure looks to -Y, X is the wearer's left."""
import bpy, os, sys, math, tempfile
import numpy as np
from mathutils import Vector, Matrix, Quaternion
from mathutils.bvhtree import BVHTree

ROOT = os.environ.get("NDL_ROOT", os.path.expanduser("~/work/nepali-dress"))
WORK = os.path.join(ROOT, "3d")
HBM = os.path.join(ROOT, "tools/hbm/human-base-meshes-bundle-v1.4.1/human_base_meshes_bundle.blend")
HBM_SHA256 = "3c121505651140ceb4d69fd1d8923f7788ffadd81672f5be14845a5f2c75c137"


def args():
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def link(o, coll=None):
    (coll or bpy.context.scene.collection).objects.link(o)
    return o


def activate(o):
    for x in list(bpy.context.selected_objects):
        x.select_set(False)
    o.select_set(True)
    bpy.context.view_layer.objects.active = o


def mesh_obj(name, verts, faces, uv=None, smooth=True, mat=None):
    """Make an object. uv is per vertex (N,2) or per loop (L,2)."""
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts, float).tolist(), [], [tuple(map(int, f)) for f in faces])
    me.update()
    if uv is not None:
        uv = np.asarray(uv, float)
        lay = me.uv_layers.new(name="UVMap")
        li = np.empty(len(me.loops), int)
        me.loops.foreach_get("vertex_index", li)
        luv = uv[li] if len(uv) == len(me.vertices) and len(uv) != len(me.loops) else uv
        lay.data.foreach_set("uv", luv.astype(np.float32).ravel())
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    o = bpy.data.objects.new(name, me)
    link(o)
    if mat is not None:
        me.materials.append(mat)
    return o


def co(o, evaluated=False):
    if evaluated:
        dg = bpy.context.evaluated_depsgraph_get()
        me = o.evaluated_get(dg).data
    else:
        me = o.data
    a = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", a)
    return a.reshape(-1, 3).astype(float)


def set_co(o, v):
    o.data.vertices.foreach_set("co", np.asarray(v, np.float32).ravel())
    o.data.update()


def apply_mods(o):
    activate(o)
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    old = o.data
    o.modifiers.clear()
    o.data = me
    me.name = o.name
    if old.users == 0:
        bpy.data.meshes.remove(old)
    return o


def bvh(*objs):
    vs, fs, n = [], [], 0
    for o in objs:
        v = co(o)
        M = np.array(o.matrix_world)
        v = v @ M[:3, :3].T + M[:3, 3]
        vs.append(v)
        for p in o.data.polygons:
            fs.append([i + n for i in p.vertices])
        n += len(v)
    return BVHTree.FromPolygons(np.concatenate(vs).tolist(), fs)


def simple_mat(name, color, rough=0.7, metal=0.0, sheen=0.0, tex=None):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Sheen Weight"].default_value = sheen
    return m


def studio(res=(640, 960), samples=48, cam=None, target=(0, 0, 0.835), dist=4.35, az=0.0, el=4.0, lens=85, bg=(0.022, 0.016, 0.014), floor=True, warm=True):
    """Soft studio: large key, fill, rim, curved backdrop."""
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.max_bounces = 6
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = "Khronos PBR Neutral"
    w = bpy.data.worlds.get("W") or bpy.data.worlds.new("W")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.85, 0.8, 0.8, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.16

    rz = Matrix.Rotation(math.radians(az), 3, "Z")

    def area(name, loc, size, power, col, aim=(0, 0, 0.95)):
        loc = rz @ Vector(loc)
        l = bpy.data.objects.get(name)
        if not l:
            d = bpy.data.lights.new(name, "AREA")
            l = link(bpy.data.objects.new(name, d))
        l.data.size = size
        l.data.energy = power
        l.data.color = col
        l.location = loc
        l.rotation_euler = (rz @ Vector(aim) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    area("Key", (-1.9, -2.6, 2.7), 1.1, 230, (1.0, 0.89, 0.76))
    area("Fill", (2.9, -2.2, 1.3), 2.2, 62, (0.84, 0.90, 1.0))
    area("RimL", (-1.9, 2.2, 2.5), 0.9, 250, (1.0, 0.88, 0.74))
    area("RimR", (2.1, 1.9, 2.2), 0.9, 250, (0.93, 0.95, 1.0))
    area("Halo", (0, 0.7, 3.3), 0.8, 150, (1.0, 0.80, 0.66), aim=(0, 4.4, 1.5))     # a soft glow on the backdrop
    bpy.data.objects["Halo"].visible_camera = False
    if floor and not bpy.data.objects.get("Cyc"):
        n, prof = 64, []
        for y in np.linspace(-6, 0.7, 8):
            prof.append((y, 0.0))
        for t in np.linspace(0, math.pi / 2, n):
            prof.append((0.8 + 4.2 * math.sin(t), 4.2 - 4.2 * math.cos(t)))
        prof.append((5.0, 9))
        v, f = [], []
        for y, z in prof:
            v += [(-12, y, z), (12, y, z)]
        for i in range(len(prof) - 1):
            f.append((2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2))
        mesh_obj("Cyc", v, f, mat=simple_mat("CycMat", bg, 1.0))
        bpy.data.materials["CycMat"].node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.0
    if bpy.data.objects.get("Cyc"):
        bpy.data.objects["Cyc"].rotation_euler = (0, 0, math.radians(az))
    c = bpy.data.objects.get("Cam")
    if not c:
        c = link(bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam")))
    sc.camera = c
    c.data.lens = lens
    c.data.sensor_fit = "VERTICAL"
    c.data.sensor_height = 36
    a, e = math.radians(az), math.radians(el)
    t = Vector(target)
    c.location = t + Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * dist
    c.rotation_euler = (t - c.location).to_track_quat("-Z", "Y").to_euler()
    return c


def render(path):
    sc = bpy.context.scene
    sc.render.image_settings.file_format = "JPEG" if path.endswith("jpg") else "PNG"
    sc.render.image_settings.quality = 90
    # no file path, date or host name in the metadata of the picture
    for k in dir(sc.render):
        if k.startswith("use_stamp"):
            setattr(sc.render, k, False)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


def turn(views, path, **kw):
    """Render the views and join them to one contact sheet."""
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, v in enumerate(views):
            studio(**{**kw, **v})
            out.append(os.path.join(tmp, f"{i}.jpg"))
            render(out[-1])
        sheet(out, path)


def sheet(paths, out, cols=None, h=900):
    """Contact sheet with the image tools of Blender's own Python (numpy only)."""
    ims = []
    for p in paths:
        im = bpy.data.images.load(p)
        w, hh = im.size
        a = np.array(im.pixels[:], np.float32).reshape(hh, w, 4)
        bpy.data.images.remove(im)
        ims.append(a)
    cols = cols or len(ims)
    H, W = ims[0].shape[:2]
    rows = math.ceil(len(ims) / cols)
    c = np.zeros((rows * H, cols * W, 4), np.float32)
    c[..., 3] = 1
    for i, a in enumerate(ims):
        r, k = divmod(i, cols)
        r = rows - 1 - r
        c[r * H:(r + 1) * H, k * W:(k + 1) * W] = a[:H, :W]
    im = bpy.data.images.new("sheet", cols * W, rows * H)
    im.pixels.foreach_set(c.ravel())
    im.filepath_raw = out
    im.file_format = "JPEG"
    im.save()
