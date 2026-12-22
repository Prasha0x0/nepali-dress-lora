"""Quick look at the bare figure: pose, face, hair, shoes and the fit of bangles."""
from garments import *

if __name__ == "__main__":
    fig = Fig(stand(head=(5, 0, -4)), frames=3)
    hr = hair(fig)
    slippers(fig)
    bs = []
    for s in "LR":
        r, M = ring_on_limb(fig, "farm." + s, "hand." + s, 0.95)
        bs.append(from_parts("b" + s, O1.bangle_set(r, 4), M))
    part(join("bangles", bs), "bangles")
    tika(fig, hr)
    add_face(fig, hr)
    finish("figure", [dict(az=0), dict(az=-38), dict(az=-18, target=(0, -.03, 1.52), dist=0.95), dict(az=-80, target=(0, -.03, 1.52), dist=0.95),
                      dict(az=-60, target=(-.22, -0.03, 0.86), dist=0.8), dict(az=-30, el=22, target=(0, -.06, 0.06), dist=1.0)], res=(480, 720), samples=24)
