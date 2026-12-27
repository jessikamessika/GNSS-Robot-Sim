"""Tests for the start check ("localize before you move", Dec 22). Fake marker sightings, no car.
Run: python3 -m pytest demo/test_start_check.py -q"""
import sys
import types

import numpy as np

sys.modules.setdefault("picamera2", types.SimpleNamespace(Picamera2=None))   # pi_drive imports it at the top

from car_frame import load_mat  # noqa: E402
from pi_drive import check_start_pose  # noqa: E402

MAT = load_mat()
MM = MAT["markers"]
START = np.array(MAT["start"])
H0 = np.radians(MAT["start_heading_deg"])


def sightings(cam_xy, heading_deg, ids=(0, 1, 2)):
    """What the camera would report (car frame) for these markers from this pose."""
    h = np.radians(heading_deg)
    c, s = np.cos(h), np.sin(h)
    out = []
    for i in ids:
        dx, dy = MM[i] - np.asarray(cam_xy, float)
        out.append({"id": i, "forward": c * dx + s * dy, "left": -s * dx + c * dy})
    return out


def test_in_the_start_box_drives():
    ok, msg = check_start_pose(sightings(START, 0), MM, START, H0)
    assert ok and msg.startswith("localized")


def test_small_placement_error_still_drives():
    ok, _ = check_start_pose(sightings(START + [0.03, -0.02], 5), MM, START, H0)
    assert ok


def test_facing_backwards_refuses():
    ok, msg = check_start_pose(sightings(START, 180), MM, START, H0)
    assert not ok and "deg off the mat direction" in msg


def test_crooked_refuses():
    ok, msg = check_start_pose(sightings(START, 30), MM, START, H0)
    assert not ok and "deg off" in msg


def test_wrong_place_refuses():
    ok, msg = check_start_pose(sightings(START + [0.40, 0.0], 0), MM, START, H0)
    assert not ok and "cm from the start box" in msg


def test_one_or_no_markers_refuses():
    assert not check_start_pose(sightings(START, 0, ids=(1,)), MM, START, H0)[0]
    ok, msg = check_start_pose([], MM, START, H0)
    assert not ok and "none" in msg


def test_run_refuses_to_drive_when_not_localized(monkeypatch):
    """Blank camera (off the mat): run() must return before the motors ever turn on."""
    import pi_drive

    class BlankCam:
        stopped = False

        def capture_array(self):
            return np.zeros((972, 1296, 3), np.uint8)

        def stop(self):
            self.stopped = True

    class Car:
        driven = False

        def forward(self, power):
            self.driven = True

    cam, px = BlankCam(), Car()
    monkeypatch.setattr(pi_drive, "open_camera", lambda **_: cam)
    monkeypatch.setattr(pi_drive, "START_CHECK_S", 0.1)
    args = types.SimpleNamespace(no_stream=True, no_imu=True, no_start_check=False, mode="turn")
    pi_drive.run(px, args)
    assert cam.stopped and not px.driven
