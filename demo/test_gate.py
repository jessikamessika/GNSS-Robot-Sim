"""Tests for the moved-marker gate (Act 3). Fake marker sightings and a fake car, no hardware.
Run: python3 -m pytest demo/test_gate.py -q"""
import sys
import time
import types

import numpy as np
import pytest

sys.modules.setdefault("picamera2", types.SimpleNamespace(Picamera2=None))   # pi_drive imports it at the top

import pi_drive  # noqa: E402
from api.sim.kalman import KalmanFilter  # noqa: E402
from car_frame import load_mat  # noqa: E402
from gate import MarkerGate  # noqa: E402
from pi_see_markers import F_PX, SIDE_M  # noqa: E402

MAT = load_mat()
MM = MAT["markers"]


def look(cam_xy, ids, moved=None, heading=0.0):
    """What the camera reports (car frame) from cam_xy. moved: {id: (dx, dy)} metres."""
    c, s = np.cos(heading), np.sin(heading)
    out = []
    for i in ids:
        dx, dy = MM[i] + np.array((moved or {}).get(i, (0, 0))) - np.asarray(cam_xy, float)
        f, l = c * dx + s * dy, -s * dx + c * dy
        out.append({"id": i, "forward": f, "left": l, "range": float(np.hypot(f, l)),
                    "bearing_deg": float(np.degrees(np.arctan2(l, f)))})
    return out


def filter_at(x, y=0.254, sigma=0.02):
    return KalmanFilter([x, y], np.eye(2) * sigma ** 2)


def screen(gate, kf, seen):
    return [o["id"] for o in gate.screen(kf, seen, 0.0, 1.4)[0]]


def test_honest_markers_pass():
    gate = MarkerGate(MM, F_PX, SIDE_M)
    # the car is really 3 cm from where the filter thinks: normal on the real car (worst about 4 cm)
    assert screen(gate, filter_at(0.336), look([0.366, 0.254], [0, 1])) == [0, 1]
    assert gate.distrusted == {}


def test_moved_marker_rejected_and_honest_one_kept():
    gate = MarkerGate(MM, F_PX, SIDE_M)
    ok, news = gate.screen(filter_at(0.336), look([0.336, 0.254], [0, 1], {1: (-0.13, 0)}), 0.0, 1.4)
    assert [o["id"] for o in ok] == [0]
    assert "REJECTED marker 1" in news[0] and "13 cm" in news[0]


def test_rejected_marker_stays_out_even_when_the_filter_gets_unsure():
    gate = MarkerGate(MM, F_PX, SIDE_M)
    seen = look([0.85, 0.254], [2], {2: (0.15, 0)})
    assert screen(gate, filter_at(0.85), seen) == []
    assert screen(gate, filter_at(0.85, sigma=0.20), seen) == []      # would pass if we let it retry


def test_small_move_caught_by_spacing():
    """5 cm slips past the position check, but the two markers are then 5 cm too close together."""
    gate = MarkerGate(MM, F_PX, SIDE_M)
    assert screen(gate, filter_at(0.336), look([0.336, 0.254], [0, 1], {1: (-0.05, 0)})) == [0]


def test_small_move_of_a_lone_marker_is_missed():
    """Known limit: one marker, moved less than the car's own doubt, gets through."""
    gate = MarkerGate(MM, F_PX, SIDE_M)
    assert screen(gate, filter_at(0.85), look([0.85, 0.254], [2], {2: (0.05, 0)})) == [2]


def test_same_marker_twice_in_one_frame_uses_neither():
    gate = MarkerGate(MM, F_PX, SIDE_M)
    seen = look([0.85, 0.254], [2]) + look([0.85, 0.254], [2], {2: (0.15, 0)})
    assert screen(gate, filter_at(0.85), seen) == []


def test_heading_check():
    gate = MarkerGate(MM, F_PX, SIDE_M)
    var, r_var = np.radians(1.0) ** 2, np.radians(3.0) ** 2
    assert gate.backsight_ok(np.radians(-6.5), 0.0, var, r_var)       # worst real backsight so far (Dec 22)
    assert not gate.backsight_ok(np.radians(20), 0.0, var, r_var)


def test_start_check_refuses_a_marker_moved_before_the_run():
    start, h0 = np.array(MAT["start"]), 0.0
    ok, msg = pi_drive.check_start_pose(look(start, [0, 1], {1: (-0.13, 0)}), MM, start, h0)
    assert not ok and "MARKERS DISAGREE" in msg and "12 cm apart, the map says 25 cm" in msg
    ok, msg = pi_drive.check_start_pose(look(start, [0, 1]) + look(start, [1], {1: (-0.1, 0)}), MM, start, h0)
    assert not ok and "twice" in msg


# ---- Whole runs through pi_drive.run() with a fake car (4x speed, so each takes about 1 s) ----

@pytest.fixture
def drive(monkeypatch, tmp_path):
    speed = 1.0

    def go(moved, no_gate=False, save_frames=False):
        car = types.SimpleNamespace(x=MAT["start"][0], v=0.0, t=time.time(), moved=False)

        def step():
            now = time.time()
            car.x += car.v * (now - car.t)
            car.t = now

        class Car:
            def forward(self, power): step(); car.v = speed
            def stop(self): step(); car.v = 0.0
            def set_dir_servo_angle(self, a): pass
            def get_distance(self): return -2

        class Cam:
            def capture_array(self): time.sleep(0.02); step(); return np.zeros((4, 4, 3), np.uint8)
            def stop(self): pass

        def measure(*_):
            here = [i for i, (a, b) in {0: (0, .42), 1: (0, .66), 2: (.70, .95)}.items() if a <= car.x <= b]
            return look([car.x, 0.254], here, moved if car.moved else None)

        def press_enter(_):
            car.moved, car.t = True, time.time()
            return ""

        for name, fake in {"open_camera": lambda **_: Cam(), "make_detector": lambda: None, "measure": measure,
                           "to_car_frame": lambda o: o, "battery_volts": lambda: 8.0, "SPEED_MPS": speed,
                           "START_CHECK_S": 0.05, "__file__": str(tmp_path / "pi_drive.py")}.items():
            monkeypatch.setattr(pi_drive, name, fake)
        monkeypatch.setattr("builtins.input", press_enter)
        pi_drive.run(Car(), types.SimpleNamespace(no_stream=True, no_imu=True, no_start_check=False, mode="stop",
                                                  spoof=list(moved), no_gate=no_gate, save_frames=save_frames))
        return car.x
    return go


RED = MAT["red_line_x"]


def test_run_moved_marker_2_without_gate_enters_the_red_zone(drive):
    assert drive({2: (0.15, 0)}, no_gate=True) > RED


def test_run_moved_marker_2_with_gate_stops_in_time(drive, capsys):
    assert drive({2: (0.15, 0)}) < RED
    out = capsys.readouterr().out
    assert "REJECTED marker 2" in out and "trusted 0 times" in out


def test_run_two_moved_markers_stops_the_car(drive, capsys):
    assert drive({1: (-0.13, 0), 2: (0.15, 0)}) < RED
    assert "can't tell which is wrong" in capsys.readouterr().out


def test_run_counts_sightings_and_saves_frames(drive, capsys, tmp_path):
    drive({}, save_frames=True)
    assert "ID 2 x0" not in capsys.readouterr().out
    folder, = (tmp_path / "runs").glob("run-*-frames")
    assert any("ids-2" in f.name for f in folder.iterdir())


def test_camera_shutter_setting(monkeypatch):
    import pi_see_markers
    calls = []

    class FakePicamera2:
        def create_video_configuration(self, **_): return {}
        def configure(self, _): pass
        def start(self): calls.append("start")
        def set_controls(self, c): calls.append(c)
        def capture_metadata(self): return {"ExposureTime": auto_us}

    monkeypatch.setattr(pi_see_markers, "Picamera2", FakePicamera2)
    monkeypatch.setattr(pi_see_markers.time, "sleep", lambda _: None)
    auto_us = 30000                                       # dim room
    pi_see_markers.open_camera()                          # no limit asked for
    pi_see_markers.open_camera(max_shutter_ms=0)          # --shutter-ms 0
    assert calls == ["start", "start"]
    pi_see_markers.open_camera(max_shutter_ms=8)
    assert calls[2:] == ["start", {"ExposureTime": 8000}]
    auto_us = 900                                         # sunny: already short, leave it alone
    pi_see_markers.open_camera(max_shutter_ms=8)
    assert calls[4:] == ["start"]
