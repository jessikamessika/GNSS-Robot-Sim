"""Find your webcam's focal length in pixels, the survey way: known distance, measured size.

1. Print one marker. MEASURE its black square with a ruler (don't trust the printer).
2. Tape it to a wall. Put the camera exactly DIST_M away, facing it straight on.
3. Run:  python demo/calibrate_focal.py
4. Copy the printed f into SIDE_M / F_PX at the top of see_markers.py.

Why it works: similar triangles. size_in_pixels / f = size_in_metres / distance.
"""
import cv2
import numpy as np
from markers import make_detector

SIDE_M = 0.043   # <-- your ruler measurement of the black square, in metres
DIST_M = 0.495    # <-- camera-to-wall distance, in metres

cap = cv2.VideoCapture(0)
det = make_detector()
sizes = []
while len(sizes) < 60:
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("No camera image. Check System Settings > Privacy & Security > Camera.")
    corners, ids, _ = det.detectMarkers(frame)
    if ids is not None:
        c = corners[0].reshape(4, 2)
        sides = [np.linalg.norm(c[k] - c[(k + 1) % 4]) for k in range(4)]
        sizes.append(np.mean(sides))
    cv2.imshow("calibrate (q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
if sizes:
    s = float(np.median(sizes))
    print(f"marker side = {s:.1f} px over {len(sizes)} frames; image is {frame.shape[1]}x{frame.shape[0]}")
    print(f"F_PX = {s * DIST_M / SIDE_M:.0f}")
