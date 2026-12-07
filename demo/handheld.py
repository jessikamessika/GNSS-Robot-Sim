"""Part 3: handheld landmark demo. Webcam + YOUR filter + live top-down map.  (Given; plumbing.)
Usage:  python demo/handheld.py        keys: q = quit, r = reset the filter

Hold the laptop with the webcam facing the map's +x direction (heading 0) and walk it toward
the markers. Cover the markers with your hand: no fixes -> ellipse grows -> STOP fires earlier.
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np

from markers import make_detector, camera_matrix, measure
from landmarks import load_marker_map, fuse_markers
from safety import predict_still, must_stop
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.sim.kalman import KalmanFilter  # noqa: E402

SIDE_M = 0.043     # <-- black square, ruler (0.070 for the printed sheet)
F_PX = 2138        # <-- from calibrate_focal.py
HEADING = 0.0      # camera faces the map's +x axis
Q = 0.10           # m per sqrt(s): how fast your belief loosens with no markers
P0 = 0.30          # m, 1-sigma start uncertainty
K_SIGMA = 3.0      # safety buffer = K_SIGMA x long-axis sigma (your P is overconfident; Step 3)

HERE = Path(__file__).parent
CFG = json.loads((HERE / "zone.json").read_text())
PX_PER_M = 600


def to_px(xy, h):
    """Map metres -> panel pixels (y up on the map, down in the image)."""
    return int(40 + xy[0] * PX_PER_M), int(h - 40 - xy[1] * PX_PER_M)


def draw_map(x, P, radius, stop, marker_map, used, seconds_since_fix):
    w = int(CFG["mat"][0] * PX_PER_M) + 80
    h = int(CFG["mat"][1] * PX_PER_M) + 80
    img = np.full((h, w, 3), 255, np.uint8)
    cv2.rectangle(img, to_px((0, 0), h), to_px(CFG["mat"], h), (160, 160, 160), 2)
    zone = np.array([to_px(p, h) for p in CFG["zone"]], np.int32)
    cv2.fillPoly(img, [zone], (200, 200, 255))
    cv2.putText(img, "NO-GO", tuple(zone[0] + [4, -8]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 2)
    for mid, xy in marker_map.items():
        c = to_px(xy, h)
        col = (0, 170, 0) if mid in used else (80, 80, 80)
        cv2.rectangle(img, (c[0] - 8, c[1] - 8), (c[0] + 8, c[1] + 8), col, -1)
        cv2.putText(img, str(mid), (c[0] + 12, c[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    centre = to_px(x, h)
    vals, vecs = np.linalg.eigh(P)                     # 95% ellipse: 2.45 sigma
    axes = tuple(int(max(1, 2.45 * np.sqrt(max(v, 0)) * PX_PER_M)) for v in vals)
    ang = -np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    cv2.ellipse(img, centre, axes, ang, 0, 360, (200, 120, 0), 2)
    cv2.circle(img, centre, int(radius * PX_PER_M), (0, 0, 255) if stop else (0, 170, 0), 2)
    cv2.circle(img, centre, 5, (200, 120, 0), -1)
    cv2.putText(img, f"buffer {radius * 100:.0f} cm   no fix {seconds_since_fix:.1f} s",
                (40, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 2)
    if stop:
        cv2.putText(img, "STOP", (w // 2 - 70, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 255), 6)
    return img


def new_filter():
    return KalmanFilter(CFG["start"], np.eye(2) * P0**2)


def main():
    marker_map = load_marker_map()
    cap = cv2.VideoCapture(0)
    det = make_detector()
    kf, K = new_filter(), None
    last_t = last_fix = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("No camera image. Check System Settings > Privacy & Security > Camera.")
        if K is None:
            K = camera_matrix(F_PX, frame.shape[1], frame.shape[0])
        now = time.time()
        predict_still(kf, now - last_t, Q)
        last_t = now
        obs = measure(frame, det, K, SIDE_M)
        used = fuse_markers(kf, obs, marker_map, HEADING, F_PX, SIDE_M)
        if used:
            last_fix = now
        stop, radius = must_stop(kf.x, kf.P, CFG["zone"], K_SIGMA)
        for m in obs:
            col = (0, 200, 0) if m["id"] in used else (0, 0, 255)
            cv2.polylines(frame, [m["corners"].astype(int)], True, col, 3)
        panel = draw_map(kf.x, kf.P, radius, stop, marker_map, used, now - last_fix)
        scale = frame.shape[0] / panel.shape[0]
        panel = cv2.resize(panel, (int(panel.shape[1] * scale), frame.shape[0]))
        view = np.hstack([frame, panel])
        cv2.imshow("handheld demo (q quit, r reset)", cv2.resize(view, None, fx=0.6, fy=0.6))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            kf = new_filter()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
