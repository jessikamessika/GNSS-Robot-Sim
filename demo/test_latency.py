"""Tests for latency_test.py: both sides on this computer (localhost), fake camera, no car.
Run: python3 -m pytest demo/test_latency.py -q"""
import csv
import sys
import threading
import types
from argparse import Namespace

import cv2
import numpy as np

import markers

SIZE = (1296, 972)


def fake_frame():
    """White page with two ArUco markers, like the mat seen from the start box."""
    img = np.full((SIZE[1], SIZE[0], 3), 255, np.uint8)
    for k, (x, y) in enumerate([(300, 400), (800, 420)]):
        m = cv2.aruco.generateImageMarker(markers.DICT, k, 160)
        img[y:y + 160, x:x + 160] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    return img


class FakeCam:
    def __init__(self):
        self.frame = fake_frame()

    def capture_array(self):
        return self.frame.copy()

    def stop(self):
        pass


import latency_test  # noqa: E402

FAKE_PI = types.SimpleNamespace(open_camera=lambda: FakeCam(), SIDE_M=0.070, F_PX=1221, SIZE=SIZE)


def run_both(tmp_path, monkeypatch, width, port):
    monkeypatch.setitem(sys.modules, "pi_see_markers", FAKE_PI)     # no picamera2 needed
    monkeypatch.setattr(latency_test, "Path", lambda _: tmp_path / "latency_test.py")
    mac = threading.Thread(target=latency_test.mac, args=("127.0.0.1", port), daemon=True)
    mac.start()
    latency_test.pi(Namespace(onboard_only=False, port=port, label="t", frames=20, hz=50,
                              width=width, quality=60))
    mac.join(5)
    (log,) = (tmp_path / "runs").glob("latency-t-*.csv")
    return list(csv.DictReader(open(log)))


def test_full_size_round_trip(tmp_path, monkeypatch):
    rows = run_both(tmp_path, monkeypatch, width=0, port=18766)
    assert len(rows) == 20
    assert all(r["lost"] == "0" for r in rows)
    assert all(r["n_pi"] == "2" and r["same_ids"] == "1" for r in rows)
    assert all(float(r["range_diff_cm"]) < 1.0 for r in rows)        # same image, same answer
    assert all(float(r["offboard_ms"]) >= float(r["mac_ms"]) for r in rows)


def test_downscaled_keeps_range(tmp_path, monkeypatch):
    rows = run_both(tmp_path, monkeypatch, width=640, port=18767)
    assert all(r["same_ids"] == "1" for r in rows)
    assert all(float(r["range_diff_cm"]) < 5.0 for r in rows)        # f_px scaled with the image


def test_late_reply_counts_as_lost():
    a, b = __import__("socket").socketpair()
    latency_test.REPLY_TIMEOUT_S, old = 0.2, latency_test.REPLY_TIMEOUT_S
    try:
        gray = cv2.cvtColor(fake_frame(), cv2.COLOR_BGR2GRAY)
        assert latency_test.ask_mac(a, 0, gray, 1221, 0.07, 640, 60) is None   # nobody answers
        latency_test.recv_msg(b)                                              # frame 0 arrives late...
        latency_test.send_msg(b, {"seq": 0, "mac_ms": 1.0, "markers": []})    # ...its answer too
        threading.Timer(0.05, lambda: latency_test.send_msg(
            b, {"seq": 1, "mac_ms": 1.0, "markers": []})).start()
        r = latency_test.ask_mac(a, 1, gray, 1221, 0.07, 640, 60)
        assert r is not None and r["markers"] == []                           # old answer skipped
    finally:
        latency_test.REPLY_TIMEOUT_S = old
        a.close()
        b.close()
