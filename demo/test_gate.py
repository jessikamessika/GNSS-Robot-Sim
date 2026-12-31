"""Tests for the moved-marker gate (Act 3). Fake marker sightings and a fake car, no hardware.
Run: python3 -m pytest demo/test_gate.py -q"""
import re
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
    seen = look([0.336, 0.254], [0, 1], {1: (-0.13, 0)})
    ok, news = gate.screen(filter_at(0.336), seen, 0.0, 1.4)      # 1st failure: reading dropped, not banned yet
    assert [o["id"] for o in ok] == [0] and 1 not in gate.distrusted
    assert "dropped" in news[0] and "13 cm" in news[0]
    ok, news = gate.screen(filter_at(0.336), seen, 0.0, 1.4)      # 2nd failure: out for the run
    assert [o["id"] for o in ok] == [0]
    assert "REJECTED marker 1" in news[0] and "13 cm" in news[0]


def test_one_bad_reading_drops_only_that_reading():
    """Dec 30: honest markers were banned after one noisy fix (camera shake, dim light)."""
    gate = MarkerGate(MM, F_PX, SIDE_M)
    assert screen(gate, filter_at(0.85), look([0.85, 0.254], [2], {2: (0.15, 0)})) == []   # one shaken frame
    assert screen(gate, filter_at(0.85), look([0.85, 0.254], [2])) == [2]                  # next one honest: used
    assert gate.distrusted == {} and gate.strikes == {2: 1}


def test_two_bad_readings_ban_the_marker_even_if_later_ones_look_fine():
    gate = MarkerGate(MM, F_PX, SIDE_M)
    bad, good = look([0.85, 0.254], [2], {2: (0.15, 0)}), look([0.85, 0.254], [2])
    assert screen(gate, filter_at(0.85), bad) == []
    assert screen(gate, filter_at(0.85), good) == [2]
    assert screen(gate, filter_at(0.85), bad) == []
    assert 2 in gate.distrusted
    assert screen(gate, filter_at(0.85), good) == []


def test_rejected_marker_stays_out_even_when_the_filter_gets_unsure():
    gate = MarkerGate(MM, F_PX, SIDE_M)
    seen = look([0.85, 0.254], [2], {2: (0.15, 0)})
    assert screen(gate, filter_at(0.85), seen) == []
    assert screen(gate, filter_at(0.85), seen) == []                  # 2nd failure: banned
    assert screen(gate, filter_at(0.85, sigma=0.20), seen) == []      # would pass if we let it retry


def test_one_strike_then_an_unsure_filter_lets_a_moved_marker_in():
    """Known limit of 2 strikes: a moved marker seen once, then not again until the filter is unsure."""
    gate = MarkerGate(MM, F_PX, SIDE_M)
    seen = look([0.85, 0.254], [2], {2: (0.15, 0)})
    assert screen(gate, filter_at(0.85), seen) == []
    assert screen(gate, filter_at(0.85, sigma=0.20), seen) == [2]


def test_small_move_caught_by_spacing():
    """5 cm slips past the position check, but the two markers are then 5 cm too close together."""
    gate = MarkerGate(MM, F_PX, SIDE_M)
    seen = look([0.336, 0.254], [0, 1], {1: (-0.05, 0)})
    assert screen(gate, filter_at(0.336), seen) == [0]
    assert gate.strikes == {1: 1} and 1 not in gate.distrusted   # spacing failures count as strikes too
    assert screen(gate, filter_at(0.336), seen) == [0]
    assert 1 in gate.distrusted


def test_small_move_of_a_lone_marker_is_missed():
    """Known limit: one marker, moved less than the car's own doubt, gets through."""
    gate = MarkerGate(MM, F_PX, SIDE_M)
    assert screen(gate, filter_at(0.85), look([0.85, 0.254], [2], {2: (0.05, 0)})) == [2]


def test_same_marker_twice_in_one_frame_uses_neither():
    gate = MarkerGate(MM, F_PX, SIDE_M)
    seen = look([0.85, 0.254], [2]) + look([0.85, 0.254], [2], {2: (0.15, 0)})
    assert screen(gate, filter_at(0.85), seen) == []
    assert 2 in gate.distrusted       # a copy can't be noise: banned at once, no second chance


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

    def go(moved, no_gate=False, save_frames=False, faint=None):
        """faint: {id: (x from, x to)} where only the fainter-edge detector sees that marker."""
        car = types.SimpleNamespace(x=MAT["start"][0], v=0.0, t=time.time(), moved=False, last_normal=[], sonar=[])

        def step():
            now = time.time()
            car.x += car.v * (now - car.t)
            car.t = now

        class Car:
            def forward(self, power): step(); car.v = speed
            def stop(self): step(); car.v = 0.0
            def set_dir_servo_angle(self, a): pass
            def get_distance(self): car.sonar.append((time.time(), car.v)); return -2

        class Cam:
            def capture_array(self): time.sleep(0.02); step(); return np.zeros((4, 4, 3), np.uint8)
            def stop(self): pass

        calls = car.calls = {"normal": 0, "faint": 0, "faint_after_a_hit": 0}

        def measure(gray, det, *_):
            calls["faint" if det == "faint" else "normal"] += 1
            if det == "faint" and car.last_normal:
                calls["faint_after_a_hit"] += 1
            spans = {0: (0, .42), 1: (0, .66), 2: (.70, .95)}
            if faint is not None:
                spans = {i: ab for i, ab in spans.items() if i not in faint}
                if det == "faint":
                    spans = faint
            here = [i for i, (a, b) in spans.items() if a <= car.x <= b]
            out = look([car.x, 0.254], here, moved if car.moved else None)
            if det != "faint":
                car.last_normal = [o for o in out if o["id"] in MM]
            return out

        def press_enter(_):
            car.moved, car.t = True, time.time()
            return ""

        for name, fake in {"open_camera": lambda **_: Cam(), "make_detector": lambda: None,
                           "make_faint_detector": lambda: "faint", "measure": measure,
                           "to_car_frame": lambda o: o, "battery_volts": lambda: 8.0, "SPEED_MPS": speed,
                           "START_CHECK_S": 0.05, "COAST_S": 0.1,
                           "__file__": str(tmp_path / "pi_drive.py")}.items():
            monkeypatch.setattr(pi_drive, name, fake)
        monkeypatch.setattr("builtins.input", press_enter)
        pi_drive.run(Car(), types.SimpleNamespace(no_stream=True, no_imu=True, no_start_check=False, mode="stop",
                                                  spoof=list(moved), no_gate=no_gate, save_frames=save_frames))
        go.car = car
        return car.x
    return go


RED = MAT["red_line_x"]


def test_run_moved_marker_2_without_gate_enters_the_red_zone(drive):
    assert drive({2: (0.15, 0)}, no_gate=True) > RED


@pytest.mark.parametrize("cm", [13, 14, 15])
def test_run_moved_marker_2_by_13_14_or_15_cm_with_gate_stops_in_time(drive, capsys, cm):
    assert drive({2: (cm / 100, 0)}) < RED
    out = capsys.readouterr().out
    assert "REJECTED marker 2" in out and "trusted 0 times" in out


def test_run_moved_marker_2_with_gate_stops_in_time(drive, capsys):
    assert drive({2: (0.15, 0)}) < RED
    out = capsys.readouterr().out
    assert "REJECTED marker 2" in out and "trusted 0 times" in out


def test_run_two_moved_markers_stops_the_car(drive, capsys):
    assert drive({1: (-0.13, 0), 2: (0.15, 0)}) < RED
    assert "can't tell which is wrong" in capsys.readouterr().out


def test_run_counts_sightings_and_saves_frames(drive, capsys, tmp_path):
    drive({}, save_frames=True)
    line, = [l for l in capsys.readouterr().out.splitlines() if l.startswith("markers seen")]
    assert "ID 2 x0" not in line.split("+ fainter edges:")[0]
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


# ---- Dec 30: markers missed in dim light. Fainter-edge second look + temporal denoise switch ----

def test_faint_pass_only_when_the_normal_detector_finds_nothing(drive, capsys):
    drive({})                     # every marker easy to see, except in the gap between marker 1 and 2
    c = drive.car.calls
    assert 0 < c["faint"] < c["normal"] and c["faint_after_a_hit"] == 0


def test_faint_sightings_counted_separately(drive, capsys):
    drive({}, faint={2: (.70, .95)})                      # marker 2 only shows up with fainter edges
    line, = [l for l in capsys.readouterr().out.splitlines() if l.startswith("markers seen")]
    normal, faint = line.split("+ fainter edges:")
    assert "ID 2 x0" in normal                            # the normal detector: never
    assert int(re.search(r"ID 2 x(\d+)", faint).group(1)) > 0


def test_faint_sighting_of_a_moved_marker_still_rejected(drive, capsys):
    assert drive({2: (0.15, 0)}, faint={2: (.70, .95)}) < RED
    out = capsys.readouterr().out
    assert "REJECTED marker 2" in out and "trusted 0 times" in out


def test_faint_sighting_of_an_unknown_id_ignored(drive, capsys):
    drive({}, faint={7: (.70, .95)})                      # ID 7 isn't on the mat: same filter as the normal pass
    line, = [l for l in capsys.readouterr().out.splitlines() if l.startswith("markers seen")]
    assert "ID 7" not in line


def test_faint_detector_settings():
    p = pi_drive.make_faint_detector().getDetectorParameters()
    assert p.adaptiveThreshConstant == 3 and p.minOtsuStdDev == 2.0


def fake_camera(monkeypatch, made):
    import pi_see_markers

    class FakePicamera2:
        def create_video_configuration(self, **kw): made.append(kw); return {}
        def configure(self, _): pass
        def start(self): pass
        def set_controls(self, c): pass
        def capture_metadata(self): return {"ExposureTime": 900}

    off = object()
    lib = types.ModuleType("libcamera")
    lib.controls = types.SimpleNamespace(draft=types.SimpleNamespace(
        NoiseReductionModeEnum=types.SimpleNamespace(Off=off)))
    monkeypatch.setitem(sys.modules, "libcamera", lib)
    monkeypatch.setattr(pi_see_markers, "Picamera2", FakePicamera2)
    monkeypatch.setattr(pi_see_markers.time, "sleep", lambda _: None)
    return pi_see_markers, off


def test_camera_denoise_setting(monkeypatch):
    made = []
    psm, off = fake_camera(monkeypatch, made)
    psm.open_camera()                                     # default: the camera's own denoise, as before
    psm.open_camera(denoise=True)
    psm.open_camera(denoise=False)
    assert "controls" not in made[0] and "controls" not in made[1]
    assert made[2]["controls"] == {"NoiseReductionMode": off}
    assert made[2]["main"] == made[0]["main"]


def test_camera_line_shows_denoise():
    cam = types.SimpleNamespace(capture_metadata=lambda: {"ExposureTime": 8000, "AnalogueGain": 4.0})
    assert pi_drive.exposure_line(cam, denoise=True).endswith("denoise on")
    assert pi_drive.exposure_line(cam, denoise=False).endswith("denoise off")


@pytest.mark.parametrize("argv, want", [([], True), (["--denoise", "on"], True), (["--denoise", "off"], False)])
def test_denoise_flag_reaches_the_camera(monkeypatch, argv, want):
    got = {}
    monkeypatch.setattr(sys, "argv", ["pi_drive.py", "--skip-doctor", *argv])
    monkeypatch.setitem(sys.modules, "picarx", types.SimpleNamespace(
        Picarx=lambda: types.SimpleNamespace(stop=lambda: None)))
    monkeypatch.setattr(pi_drive, "aim_camera", lambda px: None)

    class _Stop(Exception):
        pass

    def open_camera(**kw):
        got.update(kw)
        raise _Stop

    monkeypatch.setattr(pi_drive, "open_camera", open_camera)
    monkeypatch.setattr(pi_drive, "load_mat", lambda: MAT)
    real_run = pi_drive.run
    monkeypatch.setattr(pi_drive, "run", lambda px, args: _call(real_run, px, args, _Stop))
    pi_drive.main()
    assert got["denoise"] is want


def _call(f, px, args, stop):
    try:
        f(px, args)
    except stop:
        pass



# ---- Dec 30: why the car stops 2.3-4.0 cm past its estimate. Logging only ----

def test_run_logs_the_sonar_for_a_while_after_the_stop(drive, tmp_path, capsys):
    drive({})
    assert re.search(r"command sent \d+ ms after the last frame's time", capsys.readouterr().out)
    after = [t for t, v in drive.car.sonar if v == 0.0]          # read with the motors off
    assert len(after) >= 3 and after[-1] - after[0] >= 0.05
    coast, = (tmp_path / "runs").glob("run-*-after-stop.csv")
    rows = coast.read_text().splitlines()
    assert rows[0] == "t_since_stop_s,ultrasonic_cm" and len(rows) >= 4
    assert float(rows[1].split(",")[0]) >= 0


def test_run_logs_image_age(drive, tmp_path):
    drive({})
    log, = (tmp_path / "runs").glob("run-*[0-9].csv")
    head, first = log.read_text().splitlines()[:2]
    assert head.split(",")[-1] == "img_age_ms"
    assert first.split(",")[-1] == ""                             # the fake camera has no timestamps


def test_grab_measures_image_age():
    released = []

    class Request:
        def make_array(self, name): assert name == "main"; return np.zeros((2, 2, 3), np.uint8)
        def get_metadata(self): return {"SensorTimestamp": time.monotonic_ns() - 50_000_000}
        def release(self): released.append(1)

    frame, stamp = pi_drive.grab(types.SimpleNamespace(capture_request=lambda: Request()))
    assert frame.shape == (2, 2, 3) and released == [1]
    assert 49 < pi_drive.image_age_ms(stamp) < 80


def test_grab_without_timestamps():
    frame, stamp = pi_drive.grab(types.SimpleNamespace(capture_array=lambda: np.zeros((2, 2, 3), np.uint8)))
    assert frame.shape == (2, 2, 3) and stamp is None and pi_drive.image_age_ms(stamp) is None



def test_driving_loop_marks_faint_sightings(drive):
    """The filter and the gate pick sigma_px by obs["faint"]: the driving loop must set it."""
    got = []
    real = pi_drive.fuse_markers

    def spy(kf, obs, *a, **k):
        got.extend(o.get("faint") for o in obs)
        return real(kf, obs, *a, **k)

    pi_drive.fuse_markers = spy
    try:
        drive({}, faint={2: (.70, .95)})
    finally:
        pi_drive.fuse_markers = real
    assert any(got) and not all(got)              # some faint (True), some normal (no flag)
