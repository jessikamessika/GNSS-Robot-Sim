"""Live view for the phone page: the car's camera picture plus its position estimate, a few times a second.

The drive loop calls view.offer(...) and carries on at once. A background thread does the slow part
(shrink the picture, draw the marker outlines, make a JPEG) and writes ONE small file in memory:

    one line of JSON (position, ellipse, trail, phase ...)  +  the JPEG

remote.py hands that file to the phone, and the page draws the map. So the picture and the position on
the page always belong to the same moment. Nothing touches the SD card.

It must never slow down or stop the car:
  - offer() only stores a reference. If the thread is busy, the older picture is dropped, never queued.
  - all the maths and drawing happen in the thread. If anything fails there, the view switches itself off
    and the car drives on.
  - no stop rule reads anything from here. It only shows.

It's on only when remote.py started the script (it sets PICAR_VIEW). Over SSH nothing changes.
"""
import json
import os
import sys
import threading
import time

import cv2
import numpy as np

VIEW_HZ = 8              # pictures per second at most
VIEW_SIZE = (480, 360)   # what the phone gets. The car itself always uses the full picture
JPEG_QUALITY = 60
SIGMAS = 3.0             # the ellipse is drawn at 3 sigma, the same as the safety buffer
TRAIL_STEP_M = 0.02      # add a trail point every 2 cm
TRAIL_MAX = 400
GREEN, RED = (0, 220, 0), (0, 0, 255)      # BGR


def ellipse_of(P, k=SIGMAS):
    """2x2 covariance -> [long half-axis m, short half-axis m, direction of the long axis in degrees]."""
    var, vec = np.linalg.eigh(np.asarray(P, float))              # smallest first
    a, b = k * np.sqrt(np.maximum(var[::-1], 0.0))
    return [round(float(a), 4), round(float(b), 4), round(float(np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))), 1)]


def picture(frame, seen, rejected):
    """Small JPEG of the frame, with each marker outlined: green = used, red = rejected."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, VIEW_SIZE, interpolation=cv2.INTER_AREA)
    scale = np.array([VIEW_SIZE[0] / w, VIEW_SIZE[1] / h])
    for o in seen:
        if o.get("corners") is None:
            continue
        c = (np.asarray(o["corners"], float) * scale).round().astype(int)
        colour = RED if o["id"] in rejected else GREEN
        cv2.polylines(small, [c], True, colour, 2)
        cv2.putText(small, str(o["id"]), (int(c[:, 0].min()), int(c[:, 1].min()) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
    ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return jpg.tobytes() if ok else b""


class LiveView:
    """mat: load_mat() for the printed mat, or None for an empty floor.
    limit_m: sonar mode's "lost" limit, drawn as a dashed circle."""

    def __init__(self, mat=None, limit_m=None, path=None):
        self.path = path or os.environ.get("PICAR_VIEW")
        self.mat, self.limit_m = mat, limit_m
        self.latest, self.trail, self.final = None, [], {}
        self.new, self.ending = threading.Event(), False
        self.on = bool(self.path)
        if self.on:
            self.thread = threading.Thread(target=self._work, daemon=True)
            self.thread.start()

    def offer(self, frame=None, seen=(), rejected=(), kf=None, h=None, **facts):
        """Called from the drive loop. Never waits. kf: the position filter, h: heading in radians.
        facts: anything else for the page (phase, off_m, info ...)."""
        if self.on:
            # The filter makes new arrays when it moves, so keeping references to x and P is safe.
            xP = None if kf is None else (kf.x, kf.P)
            self.latest = (time.monotonic(), frame, list(seen), set(rejected), xP, h, facts)
            self.new.set()

    def close(self, **facts):
        """Call AFTER the motors are off. Sends the last picture, with the reason it stopped."""
        if self.on:
            self.final, self.ending = facts, True
            self.new.set()
            self.thread.join(0.5)

    def _work(self):
        if sys.platform == "linux":
            try:                                 # lower priority than the drive loop
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
            except OSError:
                pass
        try:
            while not self.ending:
                self.new.wait()
                self.new.clear()
                if self.latest is not None:
                    t0 = time.monotonic()
                    self._write(*self.latest)
                    while not self.ending and time.monotonic() - t0 < 1.0 / VIEW_HZ:
                        time.sleep(0.01)
            if self.latest is not None:
                self._write(time.monotonic(), *self.latest[1:-1], {**self.latest[-1], **self.final})
        except Exception as e:                   # whatever it is, it must not reach the drive loop
            self.on = False
            print(f"\nlive view off: {type(e).__name__}: {e} (the car isn't affected)", flush=True)

    def _write(self, t, frame, seen, rejected, xP, h, facts):
        doc = {"seq": int(t * 1000), "ids": sorted({o["id"] for o in seen}), "rejected": sorted(rejected), **facts}
        if self.mat:
            doc["map"] = {"size": list(self.mat["size"]), "start": list(self.mat["start"]),
                          "markers": {i: [float(v) for v in xy] for i, xy in self.mat["markers"].items()},
                          "red_zone": self.mat["red_zone"], "turn_zone_x": self.mat["turn_zone_x"]}
        if self.limit_m:
            doc["limit_m"] = self.limit_m
        if xP is not None:
            x, y = (round(float(v), 4) for v in xP[0])
            if not self.trail or np.hypot(x - self.trail[-1][0], y - self.trail[-1][1]) >= TRAIL_STEP_M:
                self.trail = (self.trail + [[x, y]])[-TRAIL_MAX:]
            doc.update(x=x, y=y, ellipse=ellipse_of(xP[1]), trail=self.trail)
        if h is not None:
            doc["heading_deg"] = round(float(np.degrees(h)), 1)
        body = json.dumps(doc).encode() + b"\n" + (b"" if frame is None else picture(frame, seen, rejected))
        tmp = f"{self.path}.tmp"
        with open(tmp, "wb") as f:
            f.write(body)
        os.replace(tmp, self.path)               # swap in one step: the page never reads half a file
