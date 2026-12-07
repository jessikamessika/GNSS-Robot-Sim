"""Live webcam: draw each marker with its ID, range and bearing.
Usage:  python demo/see_markers.py   (q to quit)
"""
import cv2
from markers import make_detector, camera_matrix, measure

SIDE_M = 0.043   # <-- black square, measured with a ruler
F_PX = 2138       # <-- from calibrate_focal.py

cap = cv2.VideoCapture(0)
det = make_detector()
K = None
while True:
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("No camera image. Check System Settings > Privacy & Security > Camera.")
    if K is None:
        K = camera_matrix(F_PX, frame.shape[1], frame.shape[0])
    for m in measure(frame, det, K, SIDE_M):
        x, y = m["corners"][0].astype(int)
        cv2.polylines(frame, [m["corners"].astype(int)], True, (0, 255, 0), 2)
        label = f'ID {m["id"]}: {m["range"]:.2f} m, {m["bearing_deg"]:+.0f} deg'
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        print(label, end="   ")
    print()
    cv2.imshow("markers (q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
