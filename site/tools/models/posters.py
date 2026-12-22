"""Blender: beauty renders of build/<id>.blend, written to out/ so that pack.mjs lists them. python args: <id> [poster|wide|details|sheet ...] [samples=N] [only=part,part]"""
from common import *
import catalog as CT
import materials as MT

a = args()
KEY = a[0]
MT.skin(KEY)
WHAT = [x for x in a[1:] if "=" not in x] or ["poster", "wide", "details"]
SAMPLES = int(next((x[8:] for x in a if x.startswith("samples=")), 160))
OUT = os.path.join(WORK, "out")
AZ = {"haku-patasi": -16, "gunyu-cholo": 14, "bakkhu": 14}[KEY]
# no close-up: the figure is on each picture, and the tika is a plain dot
SKIP = ("mannequin", "tika")
ONLY = next((x[5:].split(",") for x in a if x.startswith("only=")), None)
# other camera for a close-up: target, side, distance
CAM = {("gunyu-cholo", "hair"): ((0.0, 0.12, 1.28), (0.55, 1.0, 0.0), 1.9),
       ("bakkhu", "hair"): ((0.0, 0.0, 1.55), (-0.9, 0.75, 0.0), 0.95), ("haku-patasi", "hair"): ((0.0, 0.0, 1.55), (-0.9, 0.75, 0.0), 0.95)}


def main():
    bpy.ops.wm.open_mainfile(filepath=os.path.join(WORK, "build", KEY + ".blend"))
    MT.cycles([m.name for m in bpy.data.materials if m.name in MT.MATS], os.path.join(WORK, "tex"))
    MT.flush(bpy.data.objects["mannequin"])
    for n in ("Cyc", "Cam", "Key", "Fill", "RimL", "RimR", "Halo"):
        if bpy.data.objects.get(n):
            bpy.data.objects.remove(bpy.data.objects[n])
    os.makedirs(OUT, exist_ok=True)
    f = lambda n: os.path.join(OUT, f"{KEY}_{n}.jpg")
    if "sheet" in WHAT:
        v = [dict(az=0), dict(az=-38), dict(az=38), dict(az=180)]
        turn(v, os.path.join(WORK, "build", f"{KEY}_views.jpg"), res=(600, 960), samples=SAMPLES)
    if "poster" in WHAT:
        studio(res=(1600, 2400), samples=SAMPLES, az=AZ, el=3, dist=4.15)
        render(f("poster"))
    if "wide" in WHAT:
        studio(res=(2400, 1350), samples=SAMPLES, az=AZ, el=3, dist=2.55, target=(-0.30 * math.cos(math.radians(AZ)), -0.30 * math.sin(math.radians(AZ)), 1.20))
        render(f("wide"))
    if "details" in WHAT:
        for n, c in CT.PARTS[KEY].items():
            o = bpy.data.objects.get(n)
            if n in SKIP or not o or (ONLY and n not in ONLY):
                continue
            v = co(o)
            lo, hi = v.min(0), v.max(0)
            size = float(np.linalg.norm(hi - lo))
            t = np.array(c["at"], float) if "at" in c else (lo + hi) / 2
            if "at" in c:
                d = np.linalg.norm(v - t, axis=1)
                t = v[np.argmin(d)]
            view = np.array(c.get("view", t * [1, 1, 0] + np.array([0, -0.06, 0])), float)
            az = math.degrees(math.atan2(view[0], -view[1]))
            az = np.clip(az, -65, 65) if "view" not in c else az
            dist = float(np.clip(size * 2.4, 0.42, 1.5))
            if (KEY, n) in CAM:
                t, s, dist = CAM[KEY, n]
                az = math.degrees(math.atan2(s[0], -s[1]))
            studio(res=(1200, 1200), samples=max(64, SAMPLES // 2), az=az, el=8, dist=dist, target=tuple(t))
            render(f("detail_" + n))


main()
