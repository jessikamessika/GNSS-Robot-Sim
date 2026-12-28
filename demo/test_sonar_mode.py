"""Tests for sonar_mode.py. Fakes only, no car: a simulated room with walls and an ultrasonic that misses angled ones.

  uv run pytest -q demo/test_sonar_mode.py
"""
import sys
import types

import numpy as np
import pytest

sys.modules.setdefault("picamera2", types.SimpleNamespace(Picamera2=None))

import sonar_mode as sm  # noqa: E402

DT = 0.05


def feed(e, dists, h=0.0, moved=0.0, circle=0.0, t=0.0):
    """Feed a list of ultrasonic readings, DT apart. Returns the list of (state, power, steer)."""
    return [e.step(d, h, moved, circle, t + i * DT) for i, d in enumerate(dists)]


# ---- the two rules ----

def test_no_echo_is_unknown_so_it_hops_at_half_speed():
    out = feed(sm.Explorer(), [-2] * 240)                      # 12 s of silence
    assert {s for s, _, _ in out} == {"unknown"}
    assert out[0][1] == 0                                      # listens before the first hop
    assert 0.4 < np.mean([p > 0 for _, p, _ in out]) < 0.6


def test_a_far_echo_is_clear_but_only_for_half_a_second():
    e = sm.Explorer()
    assert feed(e, [150])[0][:2] == ("clear", sm.POWER)
    assert feed(e, [-2] * 9, t=0.05)[-1][:2] == ("clear", sm.POWER)     # a few missed pings are normal
    assert feed(e, [-2], t=0.60)[0][:2] == ("unknown", 0)


def test_a_double_bounce_does_not_hide_the_near_wall():
    assert feed(sm.Explorer(), [40, 240, 240])[-1][0] == "near"


def test_stops_when_lost():
    e = sm.Explorer()
    assert feed(e, [150], circle=sm.LOST_M - 0.01)[0][1] == sm.POWER
    assert feed(e, [150], circle=sm.LOST_M + 0.01, t=0.1)[0][:2] == ("done", 0) and "LOST" in e.reason


# ---- getting around something ----

def test_blocked_backs_up_checks_for_room_and_turns_right():
    e = sm.Explorer()
    feed(e, [100] * 10, moved=0.05)                            # 0.5 m driven
    assert feed(e, [15], t=0.5)[0][:2] == ("blocked", 0)
    out = feed(e, [15] * 12, t=0.55)
    assert out[0][1] == 0 and out[-1][1] < 0                   # stands still first, then reverses
    out = feed(e, [40] * 34, moved=-0.013, t=1.15)
    assert e.backed == pytest.approx(sm.BACK_M, abs=0.02)
    assert out[-1][0] == "turn" and out[-1][2] == sm.STEER_RIGHT_DEG and e.avoided == 1
    assert feed(e, [100], h=np.radians(-85), t=3.0)[0][0] == "turn"
    assert feed(e, [100], h=np.radians(-85), t=3.6)[0][0] == "clear"


def test_silence_after_a_close_echo_still_counts_as_blocked():
    e = sm.Explorer()
    feed(e, [100] * 10, moved=0.05)
    assert feed(e, [15] + [-2] * 12, t=0.5)[-1][0] == "back"


def test_one_false_close_reading_is_forgiven():
    e = sm.Explorer()
    out = feed(e, [100] * 5 + [8] + [100] * 14)
    assert out[5][:2] == ("blocked", 0) and out[-1][:2] == ("clear", sm.POWER) and e.avoided == 0


def test_never_backs_up_over_floor_it_has_not_driven():
    e = sm.Explorer()
    out = feed(e, [12] * 40)                                   # blocked from the start: nothing driven behind it
    assert not any(p < 0 for _, p, _ in out) and "boxed in" in e.reason


def test_backing_up_has_a_time_limit():
    e = sm.Explorer()
    feed(e, [100] * 10, moved=0.05)
    out = feed(e, [15] * 60, moved=0.0, t=0.5)                 # wheels stuck: it never gets anywhere
    assert sum(p < 0 for _, p, _ in out) * DT <= sm.BACK_S + 2 * DT


def test_pushed_off_course_stops():
    e = sm.Explorer()
    assert feed(e, [150], h=np.radians(-15))[0][1] > 0
    assert feed(e, [150], h=np.radians(-25), t=0.1)[0][1] == 0 and "pushed" in e.reason


def test_holds_its_heading():
    assert feed(sm.Explorer(), [150], h=np.radians(+5))[0][2] > 0       # pointing left: wheels right (servo +)
    assert feed(sm.Explorer(), [150], h=np.radians(-5))[0][2] < 0


# ---- the whole loop, in a simulated room ----

class Room:
    """Fake car, gyro and ultrasonic. Position = middle of the rear axle. It rolls on when the motors stop."""
    NOSE, TAIL, HALF_W = 0.20, 0.05, 0.08       # rear axle to nose, rear axle to tail, half the width [estimates]
    R_REAR = 0.23                               # rear axle's circle at full lock (camera's is 0.28)
    error = None

    def __init__(self, walls, pose=(0.0, 0.0, 0.0), v=0.258, lag=0.2, turn_scale=1.0, max_angle=25, seed=0):
        self.walls = [(np.array(a, float), np.array(b, float)) for a, b in walls]
        self.x, self.y, self.h = pose
        self.start = pose
        self.v_full, self.lag, self.turn_scale, self.max_angle = v, lag, turn_scale, max_angle
        self.power, self.steer, self.v, self.t = 0, 0.0, 0.0, 0.0
        self.rng, self.events, self.hit = np.random.default_rng(seed), [], None
        self.gyro_dies_at = None

    # car
    def forward(self, p): self.power = p; self.events.append(("forward", self.t))
    def backward(self, p): self.power = -p; self.events.append(("backward", self.t))
    def stop(self): self.power = 0; self.events.append(("stop", self.t))
    def set_dir_servo_angle(self, a): self.steer = a

    def get_distance(self):
        d = self.ping()
        self.tick(0.005 if d > 0 else 0.03)
        return d

    # gyro
    def snapshot(self): return float(sm.wrap_angle(self.h - self.start[2])), np.radians(1.0) ** 2
    def calibrated(self, bias_dps):
        self.tracker = types.SimpleNamespace(bias=np.radians(bias_dps))
        return self
    def age(self): return 1.0 if self.gyro_dies_at and self.t > self.gyro_dies_at else 0.01

    # clock
    def time(self): return self.t
    def sleep(self, s): self.tick(s)

    def tick(self, s):
        while s > 1e-9:
            dt = min(s, 0.01)
            s -= dt
            self.t += dt
            want = self.v_full * np.sign(self.power)
            self.v += (want - self.v) * dt / self.lag        # rolls on about 5 cm, like the car did on Dec 22
            turning = abs(self.steer) > 20
            v = self.v * (self.turn_scale if turning else 1.0)
            self.h -= v * dt / self.R_REAR * np.tan(np.radians(self.steer)) / np.tan(np.radians(30))
            self.x += v * dt * np.cos(self.h)
            self.y += v * dt * np.sin(self.h)
            if self.hit is None and self.touching():
                self.hit = (round(self.t, 2), self.power)

    def corners(self):
        f, s = np.array([np.cos(self.h), np.sin(self.h)]), np.array([-np.sin(self.h), np.cos(self.h)])
        c = np.array([self.x, self.y])
        return [c + a * f + b * s for a, b in ((self.NOSE, self.HALF_W), (self.NOSE, -self.HALF_W),
                                               (-self.TAIL, -self.HALF_W), (-self.TAIL, self.HALF_W))]

    def touching(self):
        from shapely.geometry import LineString, Polygon
        car = Polygon(self.corners())
        return any(car.intersects(LineString(w)) for w in self.walls)

    def ping(self):
        """Nearest wall in a +-12 deg beam. A wall hit at more than max_angle sends the sound away: no echo."""
        o, best = np.array([self.x, self.y]) + self.NOSE * np.array([np.cos(self.h), np.sin(self.h)]), 9.0
        for a in np.radians(np.arange(-12, 13, 4)):
            r = np.array([np.cos(self.h + a), np.sin(self.h + a)])
            for p, q in self.walls:
                e = q - p
                det = r[0] * -e[1] + e[0] * r[1]
                if abs(det) < 1e-9:
                    continue
                k, m = np.linalg.solve(np.column_stack([r, -e]), p - o)
                normal = abs(r[0] * -e[1] + r[1] * e[0]) / np.linalg.norm(e)     # cos(angle to the wall's normal)
                if 0 < k < best and 0 <= m <= 1 and np.degrees(np.arccos(min(1, normal))) < self.max_angle:
                    best = k
        if best > 2.0 or self.rng.random() < 0.05:
            return -2
        return best * 100 * (2 if self.rng.random() < 0.08 else 1) + self.rng.normal(0, 0.5)

    def off_by(self, est):
        """How far the car's own estimate is from the truth, metres."""
        dx, dy = self.x - self.start[0], self.y - self.start[1]
        c, s = np.cos(self.start[2]), np.sin(self.start[2])
        return float(np.hypot(c * dx + s * dy - est[0], -s * dx + c * dy - est[1]))


def box(x0, y0, x1, y1):
    return [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]


class QuietWatchdog:
    tripped = ""
    def __init__(self, px): pass
    def start(self): pass
    def kick(self): pass
    def disarm(self): pass


class Rows(list):
    def writerow(self, row): self.append(row)


def drive(room, monkeypatch, **kw):
    monkeypatch.setattr(sm, "time", types.SimpleNamespace(time=room.time, sleep=room.sleep))
    monkeypatch.setattr(sm, "Watchdog", QuietWatchdog)       # simulated clock: the real one is tested below
    rows = Rows()
    return sm.explore(room, room, log=rows, **kw), rows


def test_open_floor_hops_to_the_distance_limit(monkeypatch):
    room = Room([])
    why, rows = drive(room, monkeypatch, max_m=1.0)
    assert "distance limit" in why and {r[1] for r in rows} == {"unknown", "done"}
    assert room.power == 0 and room.events[-1][0] == "stop"


def test_goes_around_a_box_without_touching_it(monkeypatch):
    room = Room(box(0.9, -0.15, 1.1, 0.15))
    why, rows = drive(room, monkeypatch)
    assert room.hit is None and np.degrees(room.h) == pytest.approx(-90, abs=8)
    assert {"clear", "near", "blocked", "back", "room?", "turn", "unknown"} <= {r[1] for r in rows}


def test_gets_lost_in_a_small_room_and_says_so(monkeypatch):
    room = Room(box(-0.5, -1.2, 1.2, 0.6))
    why, rows = drive(room, monkeypatch, max_m=10)
    circles = [r[7] for r in rows]
    assert "LOST" in why and room.hit is None and room.power == 0
    assert circles == sorted(circles) and circles[-1] > sm.LOST_M         # no landmark: it only ever grows


def test_loose_gyro_wire_stops_it(monkeypatch):
    room = Room([])
    room.gyro_dies_at = 2.0
    assert "imu stale" in drive(room, monkeypatch)[0] and room.power == 0 and room.t < 2.2


def test_wheels_up_test_ends_by_itself(monkeypatch):
    """Test S2 in the quick start: propped up, a book held close from second 1 to 2. Nothing really moves."""
    room = Room([])
    room.tick = lambda s: setattr(room, "t", room.t + s)
    room.get_distance = lambda: 12 if 1.0 < room.t < 2.0 else 100
    why, rows = drive(room, monkeypatch)
    assert "turn not finished" in why and room.power == 0
    assert "backward" in {e[0] for e in room.events}


def test_dry_run_never_drives(monkeypatch):
    room = Room(box(0.5, -0.5, 0.7, 0.5))
    drive(room, monkeypatch, dry_run=True, max_s=5)
    assert {e[0] for e in room.events} == {"stop"}


def test_hung_sensor_stops_the_motors_for_good():
    import time
    room, n = Room(box(1.5, -0.5, 1.7, 0.5)), [0]
    room.snapshot, room.age = (lambda: (0.0, 1e-4)), (lambda: 0.01)

    def hang():
        n[0] += 1
        if n[0] == 10:
            assert room.power == sm.POWER                      # it was driving
            time.sleep(0.9)                                    # longer than the 0.5 s watchdog
            assert room.power == 0                             # stopped by the watchdog, not by the loop
        return 150
    room.get_distance = hang
    assert "watchdog" in sm.explore(room, room) and room.power == 0


def test_main_logs_the_run(monkeypatch, tmp_path, capsys):
    room = Room(box(0.8, -0.5, 1.0, 0.5))
    monkeypatch.setitem(sys.modules, "picarx", types.SimpleNamespace(Picarx=lambda: room))
    monkeypatch.setattr(sm, "time", types.SimpleNamespace(time=room.time, sleep=room.sleep, strftime=lambda f: "run-sonar-x.csv"))
    monkeypatch.setattr(sm, "Watchdog", QuietWatchdog)
    biases = iter([-0.402, 0.84])                              # the car was touched during the first calibration
    monkeypatch.setattr(sm, "make_heading", lambda use_imu, h0: room.calibrated(next(biases)))
    monkeypatch.setattr(sm, "__file__", str(tmp_path / "sonar_mode.py"))
    monkeypatch.setattr(sys, "argv", ["sonar_mode.py", "--skip-doctor", "--max-m", "0.5"])
    sm.main()
    out = capsys.readouterr().out
    assert "STOP: distance limit" in out and "closest echo" in out and out.count("trying again") == 1 and "could be off by" in out and room.power == 0
    assert len((tmp_path / "runs" / "run-sonar-x.csv").read_text().splitlines()) > 20


def test_does_not_drive_on_a_bad_gyro_calibration(monkeypatch, capsys):
    room = Room([])
    monkeypatch.setitem(sys.modules, "picarx", types.SimpleNamespace(Picarx=lambda: room))
    monkeypatch.setattr(sm, "make_heading", lambda use_imu, h0: room.calibrated(-0.402))
    monkeypatch.setattr(sys, "argv", ["sonar_mode.py", "--skip-doctor"])
    sm.main()
    assert "STOP: gyro calibration failed" in capsys.readouterr().out
    assert {e[0] for e in room.events} == {"stop"}


def test_battery_skips_impossible_readings(monkeypatch):
    import pi_drive
    monkeypatch.setattr(pi_drive.time, "sleep", lambda s: None)
    volts = iter([3.73, 3.73, 2.66])                           # 11.19 V twice (seen on Dec 27), then a real one
    adc = lambda pin: types.SimpleNamespace(read_voltage=lambda: next(volts))      # noqa: E731
    monkeypatch.setitem(sys.modules, "robot_hat", types.SimpleNamespace(ADC=adc))
    assert pi_drive.battery_volts() == 7.98
    volts = iter([3.73] * 5)
    assert pi_drive.battery_volts() is None
