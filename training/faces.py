"""Find faces in the training photos (YuNet, on the CPU) and write their boxes into the manifest as fractions of the photo.

python faces.py manifest.jsonl images_dir out.jsonl [sheet.jpg]
The trainers give the face area zero weight, so the LoRA learns the dress and no real face.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

MODEL = "face_detection_yunet_2023mar.onnx"
URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + MODEL


def detect(img, scales=(640, 1280, 1920)):
    """Boxes from several sizes, so that small faces in group photos are found too."""
    boxes = []
    for s in scales:
        k = s / max(img.size)
        im = img.resize((max(1, round(img.width * k)), max(1, round(img.height * k))), Image.LANCZOS)
        d = cv2.FaceDetectorYN.create(MODEL, "", im.size, 0.5, 0.3, 200)
        found = d.detect(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR))[1]
        for f in found if found is not None else []:
            x, y, w, h = f[:4]
            # wider than the detector box: forehead, chin and ears; the necklace below the chin stays in
            b = [(x - 0.15 * w) / im.width, (y - 0.20 * h) / im.height, (x + 1.15 * w) / im.width, (y + 1.08 * h) / im.height]
            b = [round(float(min(1, max(0, v))), 4) for v in b]
            c = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            if not any(o[0] < c[0] < o[2] and o[1] < c[1] < o[3] for o in boxes):
                boxes.append(b)
    return boxes


if __name__ == "__main__":
    if not Path(MODEL).exists():
        import urllib.request
        urllib.request.urlretrieve(URL, MODEL)
    rows = [json.loads(l) for l in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()]
    seen, sizes, cells = {}, {}, []
    for r in rows:
        if r["id"] not in seen:
            im = Image.open(Path(sys.argv[2]) / r["file"]).convert("RGB")
            seen[r["id"]] = detect(im)
            sizes[r["id"]] = im.size
            d = ImageDraw.Draw(im)
            for b in seen[r["id"]]:
                d.rectangle([b[0] * im.width, b[1] * im.height, b[2] * im.width, b[3] * im.height], outline="red", width=max(2, im.width // 150))
            im.thumbnail((180, 240))
            cells.append((r["id"], im))
        r["faces"], r["size"] = seen[r["id"]], sizes[r["id"]]
    Path(sys.argv[3]).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    if len(sys.argv) > 4:
        s = Image.new("RGB", (10 * 184, -(-len(cells) // 10) * 256), "white")
        d = ImageDraw.Draw(s)
        for k, (i, im) in enumerate(cells):
            s.paste(im, (k % 10 * 184, k // 10 * 256 + 14))
            d.text((k % 10 * 184, k // 10 * 256), i[-14:], fill="black")
        s.save(sys.argv[4], quality=75)
    print(len(seen), "photos,", sum(map(len, seen.values())), "faces, no face in", [i for i, b in seen.items() if not b])
