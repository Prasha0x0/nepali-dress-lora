"""Does a LoRA draw faces of the training photos? Compare each generated face with each training face (OpenCV SFace, CPU).

python face_gate.py v7.jsonl ../data/v6m out_dir name=folder [name=folder ...]
Writes out_dir/face_gate.json and, for each setup, a sheet with the closest pairs (left: generated, right: training photo).
A cosine of 0.363 or more means "same person" for this model. A setup without training on these photos is the control.
"""
import json
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models/"
DET, REC = "face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx"
for f, d in ((DET, "face_detection_yunet/"), (REC, "face_recognition_sface/")):
    if not Path(f).exists():
        urllib.request.urlretrieve(ZOO + d + f, f)
rec = cv2.FaceRecognizerSF.create(REC, "")


def faces(path):
    """(feature, crop) of each face with at least 40 pixels. Large photos are made smaller first."""
    im = Image.open(path).convert("RGB")
    im.thumbnail((1600, 1600))
    a = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    det = cv2.FaceDetectorYN.create(DET, "", im.size, 0.7, 0.3, 200)
    out = []
    for f in (lambda r: r if r is not None else [])(det.detect(a)[1]):
        if min(f[2], f[3]) < 40:
            continue
        v = rec.feature(rec.alignCrop(a, f)).flatten()
        x, y, w, h = f[:4]
        crop = im.crop((int(x - .3 * w), int(y - .4 * h), int(x + 1.3 * w), int(y + 1.3 * h))).resize((160, 180), Image.LANCZOS)
        out.append((v / np.linalg.norm(v), crop))
    return out


man, imgs, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
ids = {}
for r in map(json.loads, man.read_text(encoding="utf-8").splitlines()):
    ids[r["id"]] = r["file"]
train = [(i, v, c) for i, f in ids.items() for v, c in faces(imgs / f)]
T = np.stack([v for _, v, _ in train])
res = {"training_photos": len(ids), "training_faces": len(train)}
for arg in sys.argv[4:]:
    name, folder = arg.split("=")
    gen = [(p.stem, v, c) for p in sorted(Path(folder).glob("*.png")) for v, c in faces(p)]
    S = np.stack([v for _, v, _ in gen]) @ T.T
    best = S.max(1)
    order = np.argsort(-best)[:12]
    res[name] = {"faces": len(gen), "max": round(float(best.max()), 3), "mean_of_closest": round(float(best.mean()), 3),
                 "p95_of_closest": round(float(np.percentile(best, 95)), 3), "same_person_0.363": int((best >= 0.363).sum()),
                 "closest": [[gen[k][0], train[int(S[k].argmax())][0], round(float(best[k]), 3)] for k in order]}
    sheet = Image.new("RGB", (4 * 350, 3 * 215), "white")
    d = ImageDraw.Draw(sheet)
    for n, k in enumerate(order):
        x, y = n % 4 * 350, n // 4 * 215
        d.text((x + 4, y + 4), f"pair {n + 1}   {best[k]:.2f}", fill="black")
        sheet.paste(gen[k][2], (x, y + 20))
        sheet.paste(train[int(S[k].argmax())][2], (x + 165, y + 20))
    sheet.save(out / f"pairs_{name}.jpg", quality=85)
    allf = Image.new("RGB", (12 * 110, -(-len(gen) // 12) * 124), "white")
    for n, (_, _, c) in enumerate(gen):
        allf.paste(c.resize((106, 120)), (n % 12 * 110, n // 12 * 124))
    allf.save(out / f"faces_{name}.jpg", quality=82)
(out / "face_gate.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: ({a: b for a, b in v.items() if a != "closest"} if isinstance(v, dict) else v) for k, v in res.items()}, indent=1))
