"""Tests for the phone live view (live_view.py). No car needed.

  uv run pytest -q demo/test_live_view.py
"""
import json
import sys
import time
import types

import cv2
import numpy as np
import pytest

sys.modules.setdefault("picamera2", types.SimpleNamespace(Picamera2=None))

import live_view  # noqa: E402
import remote  # noqa: E402
from car_frame import load_mat  # noqa: E402
from live_view import LiveView, ellipse_of  # noqa: E402

FRAME = np.full((972, 1296, 3), 128, np.uint8)
CORNERS = np.array([[600, 400], [700, 400], [700, 500], [600, 500]], np.float32)


def kf(x=0.5, y=0.25, sx=0.02, sy=0.01):
    return types.SimpleNamespace(x=np.array([x, y]), P=np.diag([sx ** 2, sy ** 2]))


def read(path):
    head, _, jpg = path.read_bytes().partition(b"\n")
    return json.loads(head), jpg


def test_ellipse_is_three_sigma_and_points_along_the_long_axis():
    a, b, deg = ellipse_of(np.diag([0.01 ** 2, 0.04 ** 2]))
    assert (a, b, abs(deg)) == (0.12, 0.03, 90.0)


def test_picture_and_position_arrive_together(tmp_path):
    f = tmp_path / "view"
    v = LiveView(mat=load_mat(), path=str(f))
    v.offer(FRAME, [{"id": 1, "corners": CORNERS}, {"id": 2, "corners": CORNERS + 200}], {2}, kf(), np.radians(5),
            phase="straight", off_m=0.06)
    v.close(phase="stopped", reason="ultrasonic 14 cm")
    doc, jpg = read(f)
    assert (doc["x"], doc["y"], doc["heading_deg"], doc["ids"], doc["rejected"]) == (0.5, 0.25, 5.0, [1, 2], [2])
    assert doc["phase"] == "stopped" and doc["reason"] == "ultrasonic 14 cm" and doc["off_m"] == 0.06
    assert doc["map"]["markers"]["0"] == pytest.approx([0.548, 0.391])
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (360, 480, 3)
    green, red = img[148:186, 221].mean(0), img[222:260, 295].mean(0)      # the outlines' left sides
    assert green[1] > green[2] + 50 and red[2] > red[1] + 50


def test_off_unless_the_phone_page_started_the_script(monkeypatch, tmp_path):
    monkeypatch.delenv("PICAR_VIEW", raising=False)
    v = LiveView()
    v.offer(FRAME, kf=kf())
    v.close()
    assert not v.on and v.latest is None
    monkeypatch.setenv("PICAR_VIEW", str(tmp_path / "view"))
    assert LiveView().on


def test_a_slow_view_never_holds_up_the_drive_loop(tmp_path, monkeypatch):
    monkeypatch.setattr(live_view, "picture", lambda *a: time.sleep(0.3) or b"jpg")
    v = LiveView(path=str(tmp_path / "view"))
    slowest = 0.0
    for _ in range(100):
        t0 = time.perf_counter()
        v.offer(FRAME, kf=kf(), h=0.0, phase="straight")
        slowest = max(slowest, time.perf_counter() - t0)
        time.sleep(0.005)
    assert slowest < 0.05                        # 100 offers while each picture takes 0.3 s


def test_a_broken_view_switches_itself_off_and_the_car_drives_on(tmp_path, capsys):
    v = LiveView(path=str(tmp_path / "no" / "such" / "folder"))
    for _ in range(3):
        v.offer(FRAME, kf=kf(), h=0.0)
        time.sleep(0.1)
    v.close(phase="stopped")
    assert not v.on and "the car isn't affected" in capsys.readouterr().out


def test_close_gives_up_after_half_a_second(tmp_path, monkeypatch):
    monkeypatch.setattr(live_view, "picture", lambda *a: time.sleep(3) or b"")
    v = LiveView(path=str(tmp_path / "view"))
    v.offer(FRAME)
    t0 = time.time()
    v.close()
    assert time.time() - t0 < 1.0                # STOP force-kills after 3 s, so this must be well under


def test_page_only_gets_newer_pictures(tmp_path):
    f = tmp_path / "view"
    assert remote.read_view(str(f)) is None      # nothing yet
    v = LiveView(path=str(f))
    v.offer(FRAME, kf=kf())
    v.close()
    body, age = remote.read_view(str(f))
    assert body == f.read_bytes() and 0 <= age < 2000
    assert remote.read_view(str(f), str(read(f)[0]["seq"])) is None
