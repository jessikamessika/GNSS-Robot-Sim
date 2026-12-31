"""Finds objects in one picture with a small neural network (YOLO, run by the ncnn library).

    spotter = Spotter("models/yolo26n_ncnn_model", {"person": 0.5})
    for d in spotter.spot(frame):  print(d.name, d.conf, d.box)

How it works, in three steps:
  1. fit()     shrink the picture to 640 x 480, the size the model expects
  2. the model gives thousands of guesses: a box, plus a score from 0 to 1 for every class
  3. decode()  drop the weak guesses, then keep only the best of any boxes that overlap

It knows nothing about pallets, driving or the camera, so it works for any class the model knows.
"""
import sys
from collections import namedtuple
from pathlib import Path

import cv2
import numpy as np

# ncnn lives in its own folder on the Pi, so it can't disturb the camera's libraries.
sys.path.append(str(Path.home() / "vision-libs"))

Detection = namedtuple("Detection", "name conf box")      # box = (left, top, right, bottom) in frame pixels

OVERLAP = 0.5        # two boxes of the same class sharing more than this are one object
GREY = 114           # padding colour the model was trained with


def fit(frame, size):
    """Resize to size (width, height) without stretching, padding the rest with grey.
    Returns (picture, scale, pad_x, pad_y). A 4:3 camera frame needs no padding."""
    w, h = size
    fh, fw = frame.shape[:2]
    scale = min(w / fw, h / fh)
    nw, nh = round(fw * scale), round(fh * scale)
    x, y = (w - nw) // 2, (h - nh) // 2
    out = np.full((h, w, 3), GREY, np.uint8)
    out[y:y + nh, x:x + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, scale, x, y


def decode(raw, names, wanted, scale, pad_x, pad_y, frame_size):
    """Model output -> list of Detection, best first.
    raw: one column per guess: centre x, centre y, width, height, then one score per class.
    wanted: {class name: lowest confidence that counts}."""
    fw, fh = frame_size
    found = []
    for i, name in names.items():
        if name not in wanted:
            continue
        scores = raw[4 + i]
        keep = scores >= wanted[name]
        if not keep.any():
            continue
        cx, cy, w, h = raw[:4, keep]
        s = scores[keep]
        xywh = np.stack([cx - w / 2, cy - h / 2, w, h], axis=1)
        for j in np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), s.tolist(), 0.0, OVERLAP)).flatten():
            left, top, bw, bh = xywh[j]
            box = [(left - pad_x) / scale, (top - pad_y) / scale,
                   (left + bw - pad_x) / scale, (top + bh - pad_y) / scale]
            box = np.clip(box, 0, [fw, fh, fw, fh]).round().astype(int)
            found.append(Detection(name, float(s[j]), tuple(int(v) for v in box)))
    return sorted(found, key=lambda d: -d.conf)


def read_metadata(model_dir):
    """Class names and picture size, from the metadata.yaml saved next to the model.
    Read by hand so the Pi doesn't need a YAML library."""
    names, size, section = {}, [], None
    for line in (Path(model_dir) / "metadata.yaml").read_text().splitlines():
        if line and not line[0].isspace() and not line.startswith("-"):
            section = line.split(":")[0]
        elif section == "names":
            i, name = line.strip().split(":", 1)
            names[int(i)] = name.strip().strip("'\"")
        elif section == "imgsz":
            size.append(int(line.strip().lstrip("- ")))
    height, width = size
    return names, (width, height)


class Spotter:
    def __init__(self, model_dir, wanted=None, threads=4):
        """wanted: {class name: lowest confidence}. None = every class the model knows, from 0.4 up."""
        import ncnn
        self._ncnn = ncnn
        self.names, self.size = read_metadata(model_dir)
        self.wanted = wanted or {n: 0.4 for n in self.names.values()}
        missing = set(self.wanted) - set(self.names.values())
        if missing:
            raise ValueError(f"this model doesn't know: {', '.join(sorted(missing))}")
        self.net = ncnn.Net()
        self.net.opt.num_threads = threads
        for load, f in ((self.net.load_param, "model.ncnn.param"), (self.net.load_model, "model.ncnn.bin")):
            path = Path(model_dir) / f
            if not path.exists() or load(str(path)) != 0:
                raise FileNotFoundError(f"can't load {path}")

    def spot(self, frame):
        """frame: a BGR picture (what the car's camera and cv2.imread both give)."""
        pic, scale, x, y = fit(frame, self.size)
        rgb = cv2.cvtColor(pic, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        # ncnn.Mat only points at this array, it doesn't copy it. So `pixels` must stay a named variable:
        # written inline, Python frees it early and the model reads garbage (hundreds of "100%" objects).
        pixels = np.ascontiguousarray(rgb.transpose(2, 0, 1))
        ex = self.net.create_extractor()
        ex.input("in0", self._ncnn.Mat(pixels))
        code, out = ex.extract("out0")
        if code != 0:
            raise RuntimeError(f"the model failed (ncnn code {code})")
        return decode(np.array(out), self.names, self.wanted, scale, x, y, frame.shape[1::-1])


def draw(frame, detections):
    """A copy of the frame with each box and its confidence drawn on."""
    out = frame.copy()
    for d in detections:
        l, t, r, b = d.box
        cv2.rectangle(out, (l, t), (r, b), (0, 220, 0), 3)
        cv2.putText(out, f"{d.name} {d.conf:.0%}", (l + 4, max(t - 8, 24)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 0), 2)
    return out
