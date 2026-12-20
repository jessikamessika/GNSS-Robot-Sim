"""Shared helpers for the landmark demo: detect ArUco markers and measure them.

Conventions (same as ROS, so tf2 later feels familiar):
  forward = metres straight ahead of the camera
  left    = metres to the left of the camera (right is negative)
  bearing = degrees, positive = marker is to the LEFT
"""
import cv2
import numpy as np

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def make_detector():
    return cv2.aruco.ArucoDetector(DICT, cv2.aruco.DetectorParameters())


def camera_matrix(f_px, width, height):
    """Simple pinhole camera: focal length f (pixels), centre of the image."""
    return np.array([[f_px, 0, width / 2],
                     [0, f_px, height / 2],
                     [0, 0, 1]], dtype=np.float64)


def marker_corners_3d(side_m):
    """Marker corners in the marker's own frame, in the order OpenCV detects them
    (top-left, top-right, bottom-right, bottom-left)."""
    h = side_m / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float32)


def measure(frame, detector, K, side_m):
    """Find every marker in one image. Returns a list of dicts:
    {id, forward, left, range, bearing_deg, corners}."""
    corners, ids, _ = detector.detectMarkers(frame)
    out = []
    if ids is None:
        return out
    obj = marker_corners_3d(side_m)
    for c, i in zip(corners, ids.ravel()):
        ok, rvec, tvec = cv2.solvePnP(obj, c.reshape(4, 2), K, None,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        x_right, y_down, z_fwd = tvec.ravel()  # OpenCV camera frame: x right, y down, z forward
        forward, left = float(z_fwd), float(-x_right)
        out.append({
            "id": int(i),
            "forward": forward,
            "left": left,
            "down": float(y_down),             # below the camera's centre line (car_frame.py uses it)
            "range": float(np.hypot(forward, left)),
            "bearing_deg": float(np.degrees(np.arctan2(left, forward))),
            "corners": c.reshape(4, 2),
        })
    return out
