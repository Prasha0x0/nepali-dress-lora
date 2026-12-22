"""Reverse diffusion of a point cloud, computed exactly.

The data are the surface points of a dress in 6 dimensions: position and colour. For a finite set of points, the
best possible denoiser has a closed form: the mean of all data points, weighted by how well each one explains the
noisy sample. We draw random normal noise and follow the probability-flow ODE (DDIM steps) with this denoiser.
No sample knows its target. Eight states are saved for the site.

in:  <id>-points.bin (12 bytes for each point, see models.json)   out: <id>-path.bin
use: python diffuse_points.py <models dir> <out dir> [samples] [data cap] [ids, with commas]
"""
import json, struct, sys, time
from pathlib import Path
import numpy as np, torch

STATES, STEPS, COLOUR = 8, 60, 0.55
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
M = int(sys.argv[3]) if len(sys.argv) > 3 else 26000
N = int(sys.argv[4]) if len(sys.argv) > 4 else 48000
ONLY = sys.argv[5].split(",") if len(sys.argv) > 5 else None
for m in json.load(open(src / "models.json", encoding="utf-8"))["models"]:
    if ONLY and m["id"] not in ONLY: continue
    torch.manual_seed(20261222)
    t0 = time.time()
    raw = np.frombuffer((src / m["points"]).read_bytes(), dtype=np.dtype([("p", "<u2", 3), ("c", "u1", 3), ("i", "u1"), ("n", "i1", 2)]))[:N]
    lo, hi = np.array(m["pointsBounds"]["min"], np.float32), np.array(m["pointsBounds"]["max"], np.float32)
    P = raw["p"] / 65535 * (hi - lo) + lo
    C = raw["c"] / 255
    pm, ps = P.mean(0), P.std()
    cm = C.mean(0)
    # Colour noise has the colour statistics of the dress, so the loose threads already have its dyes.
    L = np.linalg.cholesky(np.cov(C.T) + np.eye(3) * 4e-4).astype(np.float32)
    X = torch.tensor(np.concatenate([(P - pm) / ps, (C - cm) @ np.linalg.inv(L).T * COLOUR], 1), dtype=torch.float32)
    # Variance-preserving schedule on the log signal-to-noise ratio, from almost pure noise to almost no noise.
    lam = torch.linspace(-4.6, 6.5, STEPS + 1)
    al, sg = torch.sigmoid(lam).sqrt(), torch.sigmoid(-lam).sqrt()
    x = torch.randn(M, 6)
    x2 = (X * X).sum(1)
    def denoise(x, a, s):
        out = torch.empty_like(x)
        for k in range(0, M, 1024):
            q = x[k:k + 1024]
            w = (a * (q @ X.T) - 0.5 * a * a * x2) / (s * s)
            out[k:k + 1024] = torch.softmax(w, 1) @ X
        return out
    want = np.round(np.linspace(0, STEPS, STATES)).astype(int)
    want[1:-1] = np.round(STEPS * np.array([.16, .30, .42, .54, .66, .82])).astype(int)
    keep = [x.clone()]
    for i in range(STEPS):
        x0 = denoise(x, al[i], sg[i])
        eps = (x - al[i] * x0) / sg[i]
        x = al[i + 1] * x0 + sg[i + 1] * eps
        if i + 1 == STEPS: x = denoise(x, al[-1], sg[-1])
        if i + 1 in want[1:]: keep.append(x.clone())
    S = torch.stack(keep, 1).numpy()                       # M, 8, 6
    pos = S[..., :3] * ps + pm
    col = np.clip(S[..., 3:] / COLOUR @ L.T + cm, 0, 1)
    a, b = pos.reshape(-1, 3).min(0), pos.reshape(-1, 3).max(0)
    q = np.round((pos - a) / (b - a) * 65535).astype("<u2")
    c = (np.round(col[..., 0] * 31).astype(np.uint16) << 11) | (np.round(col[..., 1] * 63).astype(np.uint16) << 5) | np.round(col[..., 2] * 31).astype(np.uint16)
    out = np.concatenate([q, c[..., None].astype("<u2")], 2)
    f = dst / f"{m['id']}-path.bin"
    f.write_bytes(struct.pack("<II6f", M, STATES, *a, *(b - a)) + out.tobytes())
    k = min(M, 9000)                                        # a small file for phones
    (dst / f"{m['id']}-path-lite.bin").write_bytes(struct.pack("<II6f", k, STATES, *a, *(b - a)) + out[:k].tobytes())
    print(m["id"], M, "samples of", len(X), "points,", f.stat().st_size, "bytes,", round(time.time() - t0), "s", flush=True)
