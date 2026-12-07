"""No camera needed: render a marker at a known pose, check measure() finds it.
Usage:  python -m pytest demo/test_markers.py
"""
import cv2
import numpy as np
from markers import DICT, make_detector, camera_matrix, marker_corners_3d, measure


def render(side_m, forward, left, yaw_deg=0.0, f=900, w=1280, h=720):
    """Fake camera image of marker 7, `forward` m ahead and `left` m to the left."""
    K = camera_matrix(f, w, h)
    face_camera, _ = cv2.Rodrigues(np.array([np.pi, 0, 0]))
    turn, _ = cv2.Rodrigues(np.array([0, np.radians(yaw_deg), 0]))
    rvec, _ = cv2.Rodrigues(turn @ face_camera)
    tvec = np.array([-left, 0.0, forward])
    img_pts, _ = cv2.projectPoints(marker_corners_3d(side_m), rvec, tvec, K, None)
    m = cv2.aruco.generateImageMarker(DICT, 7, 400)
    m = cv2.copyMakeBorder(m, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=255)
    src = np.float32([[50, 50], [450, 50], [450, 450], [50, 450]])
    H = cv2.getPerspectiveTransform(src, img_pts.reshape(4, 2).astype(np.float32))
    return cv2.warpPerspective(m, H, (w, h), borderValue=255), K


def test_straight_ahead():
    frame, K = render(0.05, forward=0.40, left=0.0)
    (m,) = measure(frame, make_detector(), K, 0.05)
    assert m["id"] == 7
    assert abs(m["range"] - 0.40) < 0.01
    assert abs(m["bearing_deg"]) < 1.0


def test_left_is_positive():
    frame, K = render(0.05, forward=0.50, left=0.10, yaw_deg=20)
    (m,) = measure(frame, make_detector(), K, 0.05)
    assert abs(m["left"] - 0.10) < 0.01
    assert m["bearing_deg"] > 0


def test_wrong_size_scales_range():
    # If you type the wrong marker size, every range is off by the same ratio.
    frame, K = render(0.05, forward=0.40, left=0.0)
    (m,) = measure(frame, make_detector(), K, 0.10)
    assert abs(m["range"] - 0.80) < 0.02


def test_no_marker():
    assert measure(np.full((720, 1280), 255, np.uint8), make_detector(),
                   camera_matrix(900, 1280, 720), 0.05) == []
