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


def test_run_refuses_to_drive_when_not_localized(monkeypatch, tmp_path):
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
    monkeypatch.setattr(pi_drive, "LAST_START_CHECK", tmp_path / "last_start_check.jpg")
    args = types.SimpleNamespace(no_stream=True, no_imu=True, no_start_check=False, mode="turn")
    pi_drive.run(px, args)
    assert cam.stopped and not px.driven
    assert (tmp_path / "last_start_check.jpg").exists()


# ---- Dec 30: dim light, 8 ms exposure: the start check saw 1 marker. Second look with fainter edges ----

class ShadeCam:
    """Frame n is a flat grey of brightness 10 * (n + 1), so a saved frame says which one it was."""

    def __init__(self):
        self.n = -1

    def capture_array(self):
        self.n += 1
        return np.full((60, 80, 3), min(250, 10 * (self.n + 1)), np.uint8)


def check(monkeypatch, tmp_path, normal, faint, cam_xy=None, faint_frames=None, heading_deg=0):
    """normal / faint: marker IDs each detector reports. faint_frames: only these frame numbers get them."""
    import pi_drive
    cam, calls = ShadeCam(), {"normal": 0, "faint": 0}
    where = START if cam_xy is None else cam_xy

    def measure(gray, det, *_):
        calls[det] += 1
        ids = normal if det == "normal" else faint
        if det == "faint" and faint_frames is not None and cam.n not in faint_frames:
            ids = ()
        return sightings(where, heading_deg, ids)

    monkeypatch.setattr(pi_drive, "measure", measure)
    monkeypatch.setattr(pi_drive, "to_car_frame", lambda o: o)
    monkeypatch.setattr(pi_drive, "LAST_START_CHECK", tmp_path / "last_start_check.jpg")
    ok, msg, _ = pi_drive.start_check(cam, "normal", None, MM, START, H0, seconds=0.05, faint_det="faint")
    return ok, msg, calls, cam


def test_faint_look_rescues_a_dim_start(monkeypatch, tmp_path):
    ok, msg, calls, _ = check(monkeypatch, tmp_path, normal=(0,), faint=(0, 1))
    assert ok and msg.startswith("localized") and "faint-edge" in msg
    assert not (tmp_path / "last_start_check.jpg").exists()


def test_no_faint_look_when_the_normal_detector_sees_two(monkeypatch, tmp_path):
    ok, msg, calls, _ = check(monkeypatch, tmp_path, normal=(0, 1), faint=(0, 1, 2))
    assert ok and "faint-edge" not in msg and calls["faint"] == 0


def test_faint_look_outside_the_start_box_still_refused(monkeypatch, tmp_path, capsys):
    ok, msg, *_ = check(monkeypatch, tmp_path, normal=(0,), faint=(0, 1), cam_xy=START + [0.40, 0.0])
    assert not ok and "cm from the start box" in msg
    assert (tmp_path / "last_start_check.jpg").exists() and "last_start_check.jpg" in capsys.readouterr().out


def test_faint_look_crooked_car_still_refused(monkeypatch, tmp_path):
    ok, msg, *_ = check(monkeypatch, tmp_path, normal=(), faint=(0, 1), heading_deg=30)
    assert not ok and "deg off" in msg


def test_faint_look_unknown_id_does_not_count(monkeypatch, tmp_path):
    import pi_drive
    seen7 = sightings(START, 0, (0,)) + [{"id": 7, "forward": 0.5, "left": 0.0}]
    monkeypatch.setattr(pi_drive, "measure", lambda g, det, *_: seen7 if det == "faint" else sightings(START, 0, (0,)))
    monkeypatch.setattr(pi_drive, "to_car_frame", lambda o: o)
    monkeypatch.setattr(pi_drive, "LAST_START_CHECK", tmp_path / "last_start_check.jpg")
    ok, msg, _ = pi_drive.start_check(ShadeCam(), "normal", None, MM, START, H0, seconds=0.05, faint_det="faint")
    assert not ok and "needs 2" in msg and "7" not in msg.split("needs")[0]


def test_faint_look_seeing_less_keeps_the_normal_result(monkeypatch, tmp_path):
    ok, msg, calls, _ = check(monkeypatch, tmp_path, normal=(1,), faint=())
    assert not ok and "[1]" in msg and calls["faint"] > 0


def test_refused_check_saves_its_best_frame(monkeypatch, tmp_path, capsys):
    import cv2
    ok, msg, _, cam = check(monkeypatch, tmp_path, normal=(), faint=(0,), faint_frames={2})
    assert not ok and cam.n >= 3                               # frame 2 was the only one with a marker
    saved = cv2.imread(str(tmp_path / "last_start_check.jpg"))
    assert abs(float(saved.mean()) - 30) < 3
    assert str(tmp_path / "last_start_check.jpg") in capsys.readouterr().out


# ---- Dec 30: start the filter where the still start-check frames put the camera, not at mat["start"] ----

def still_check(monkeypatch, tmp_path, frames):
    """frames: one list of sightings per camera frame. Returns start_check's (ok, msg, start_xy)."""
    import pi_drive
    cam = ShadeCam()
    monkeypatch.setattr(pi_drive, "measure",
                        lambda g, det, *_: frames[min(cam.n, len(frames) - 1)] if det == "normal" else [])
    monkeypatch.setattr(pi_drive, "to_car_frame", lambda o: o)
    monkeypatch.setattr(pi_drive, "LAST_START_CHECK", tmp_path / "last_start_check.jpg")
    clock = iter(range(10 ** 6))
    monkeypatch.setattr(pi_drive.time, "time", lambda: next(clock) * 0.01)   # 10 ms per call
    # start_check calls time.time() once to set the end, then once per frame
    return pi_drive.start_check(cam, "normal", None, MM, START, H0, seconds=len(frames) * 0.01 + 0.005,
                                faint_det="faint")


def test_start_is_the_average_of_the_still_frames(monkeypatch, tmp_path):
    where = START + [0.03, -0.01]                                 # the car was put down 3 cm off the box centre
    rng = np.random.default_rng(1)
    noisy = [sightings(where + rng.normal(0, 0.01, 2), 0, (0, 1)) for _ in range(20)]
    ok, msg, start = still_check(monkeypatch, tmp_path, noisy)
    assert ok and np.linalg.norm(start - where) < 0.006           # 20 frames of 1 cm noise: ~2 mm
    assert "20 frames" in msg


def test_start_average_skips_frames_with_fewer_than_2_markers(monkeypatch, tmp_path):
    where = START + [0.02, 0.0]
    frames = [sightings(where, 0, (0, 1)), sightings(START + [0.09, 0.0], 0, (1,)), sightings(where, 0, (0, 1))]
    ok, msg, start = still_check(monkeypatch, tmp_path, frames)
    assert ok and np.allclose(start, where) and "2 frames" in msg


def test_start_average_skips_frames_that_break_a_start_rule(monkeypatch, tmp_path):
    """A frame that alone would be refused (here: crooked by 30 deg) must not pull the start."""
    where = START + [0.02, 0.0]
    frames = [sightings(where, 0, (0, 1))] * 3 + [sightings(START + [0.08, 0.05], 30, (0, 1))]
    ok, msg, start = still_check(monkeypatch, tmp_path, frames)
    assert ok and np.allclose(start, where) and "3 frames" in msg


def test_start_average_keeps_the_limits(monkeypatch, tmp_path):
    ok, msg, start = still_check(monkeypatch, tmp_path, [sightings(START + [0.40, 0.0], 0, (0, 1))] * 5)
    assert not ok and "cm from the start box" in msg and start is None


def run_start(monkeypatch, no_start_check, where):
    """Run pi_drive.run() until the filter is made; return the position it was started at."""
    import pi_drive
    made = {}

    class Made(Exception):
        pass

    def kf(x0, P0):
        made["x0"] = np.asarray(x0, float)
        raise Made

    cam = ShadeCam()
    cam.stop = lambda: None
    monkeypatch.setattr(pi_drive, "open_camera", lambda **_: cam)
    monkeypatch.setattr(pi_drive, "make_detector", lambda: "normal")
    monkeypatch.setattr(pi_drive, "make_faint_detector", lambda: "faint")
    monkeypatch.setattr(pi_drive, "measure",
                        lambda g, det, *_: sightings(where, 0, (0, 1)) if det == "normal" else [])
    monkeypatch.setattr(pi_drive, "to_car_frame", lambda o: o)
    monkeypatch.setattr(pi_drive, "make_heading", lambda use_imu, h0: None)
    monkeypatch.setattr(pi_drive, "KalmanFilter", kf)
    monkeypatch.setattr(pi_drive, "START_CHECK_S", 0.05)
    args = types.SimpleNamespace(no_stream=True, no_imu=True, no_start_check=no_start_check, mode="stop")
    try:
        pi_drive.run(types.SimpleNamespace(), args)
    except Made:
        pass
    return made["x0"]


def test_run_starts_the_filter_at_the_measured_start(monkeypatch):
    where = START + [0.03, -0.02]
    assert np.allclose(run_start(monkeypatch, False, where), where)


def test_run_without_start_check_starts_at_the_mat_start(monkeypatch):
    assert np.allclose(run_start(monkeypatch, True, START + [0.03, -0.02]), START)


# ---- Dec 31: the lane line follows the parked car, so it doesn't swing left at the start ----

def test_lane_line_follows_the_parked_car():
    from pi_drive import lane_line
    assert np.isclose(lane_line(0.231, 0.254), 0.231)


def test_lane_line_always_meets_the_red_zone():
    """Even parked as far off as the start check allows, a car on its lane line must still stop for the red zone."""
    from pi_drive import LANE_SHIFT_MAX_M, START_POS_M, lane_line
    from safety import must_stop
    surest = np.eye(2) * 1e-8                                     # the smallest buffer there is (2 cm)
    for off in (-START_POS_M, START_POS_M):
        y = lane_line(START[1] + off, START[1])
        assert np.isclose(abs(y - START[1]), LANE_SHIFT_MAX_M)
        assert must_stop([MAT["red_line_x"] - 0.01, y], surest, MAT["red_zone"])[0]


def first_steer(monkeypatch, tmp_path, where):
    """Run pi_drive.run() up to the lane hold's first steering command; return it in degrees."""
    import pi_drive

    class Done(Exception):
        pass

    class Car:
        driving, steer = False, None
        def forward(self, power): self.driving = True
        def stop(self): self.driving = False
        def get_distance(self): return 100
        def set_dir_servo_angle(self, a):
            if self.driving:
                self.steer = a
                raise Done

    cam, car = ShadeCam(), Car()
    cam.stop = lambda: None
    seen = [dict(o, range=float(np.hypot(o["forward"], o["left"])),
                 bearing_deg=float(np.degrees(np.arctan2(o["left"], o["forward"])))) for o in sightings(where, 0, (0, 1))]
    head = types.SimpleNamespace(snapshot=lambda: (0.0, np.radians(1.0) ** 2), backsight=lambda z, v: None,
                                 stop=lambda: None, hz=0.0)
    for name, fake in {"open_camera": lambda **_: cam, "make_detector": lambda: "normal",
                       "make_faint_detector": lambda: "faint", "to_car_frame": lambda o: o,
                       "measure": lambda g, det, *_: seen if det == "normal" else [],
                       "make_heading": lambda use_imu, h0: head, "battery_volts": lambda: 8.0,
                       "START_CHECK_S": 0.05, "COAST_S": 0.0, "__file__": str(tmp_path / "pi_drive.py")}.items():
        monkeypatch.setattr(pi_drive, name, fake)
    try:
        pi_drive.run(car, types.SimpleNamespace(no_stream=True, no_imu=False, no_start_check=False, mode="stop"))
    except Done:
        pass
    return car.steer


def test_run_parked_off_the_line_does_not_steer_at_once(monkeypatch, tmp_path):
    assert abs(first_steer(monkeypatch, tmp_path, START + [0.0, -0.023])) < 0.5    # was -4 deg (left)
