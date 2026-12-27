"""Tests for follow_me.py. Fakes only, no car. The camera tests draw a real card, so detection is real.

  uv run pytest -q demo/test_follow_me.py
"""
import sys
import types

import cv2
import numpy as np

sys.modules.setdefault("picamera2", types.SimpleNamespace(Picamera2=None))

import follow_me as fm  # noqa: E402
from markers import DICT  # noqa: E402


def card(rng, bearing=0.0):
    b = np.radians(bearing)
    return {"forward": rng * np.cos(b), "left": rng * np.sin(b), "range": rng, "bearing_deg": bearing}


def settle(f, c, dist=-2, t=0.0):
    for i in range(fm.SEEN_FRAMES):
        out = f.step(c, dist, t + i * 0.05)
    return out


def test_does_not_move_until_the_card_is_confirmed():
    f = fm.Follower()
    assert f.step(None, -2, 0.0)[:2] == ("no card", 0)
    assert f.step(card(1.0), -2, 0.05)[1] == 0
    assert settle(f, card(1.0), t=0.1)[:2] == ("following", fm.POWER)


def test_steers_toward_the_card():
    assert settle(fm.Follower(), card(1.0, +20))[2] < 0      # card on the left: wheels left (servo -)
    assert settle(fm.Follower(), card(1.0, -20))[2] > 0
    assert settle(fm.Follower(), card(1.0, -80))[2] == fm.STEER_MAX_DEG


def test_stops_near_the_card_without_twitching():
    f = fm.Follower()
    settle(f, card(0.6))
    assert f.step(card(0.45), -2, 1.0)[1] == fm.POWER        # still closing in
    assert f.step(card(0.39), -2, 1.1)[1] == 0
    assert f.step(card(0.45), -2, 1.2)[1] == 0               # inside the gap: stays put
    assert f.step(card(0.55), -2, 1.3)[1] == fm.POWER


def test_lost_card_stops_after_the_limit_not_before():
    f = fm.Follower()
    settle(f, card(1.0))                                     # last seen at t = 0.10
    assert f.step(None, -2, 0.55)[1] == fm.POWER
    assert f.step(None, -2, 0.65)[:2] == ("no card", 0)
    assert f.step(card(1.0), -2, 0.70)[1] == 0               # one sighting isn't enough to start again


def test_starts_on_three_sightings_even_with_gaps_but_not_on_old_ones():
    f = fm.Follower()
    powers = [f.step(c, -2, i * 0.05)[1] for i, c in enumerate([card(1.0), None, card(1.0), None, card(1.0)])]
    assert powers == [0, 0, 0, 0, fm.POWER]
    f = fm.Follower()
    assert [f.step(card(1.0), -2, t)[1] for t in (0.0, 0.4, 0.8, 1.2)] == [0, 0, 0, 0]


def test_second_look_finds_a_dim_card():
    """A dark, noisy image of the card at 0.8 m: the normal detector misses it, the second look doesn't."""
    w = World((0.8, 0.0))
    gray = cv2.cvtColor(w.capture_array(), cv2.COLOR_BGR2GRAY).astype(np.float32)
    noise = cv2.GaussianBlur(np.random.default_rng(0).normal(0, 1, gray.shape).astype(np.float32), (0, 0), 0.8)
    dim = np.clip(8 + 0.11 * gray + 6 * noise / noise.std(), 0, 255).astype(np.uint8)
    finder = fm.CardFinder(7)
    assert not any(o["id"] == 7 for o in fm.measure(dim, finder.det, finder.K, fm.SIDE_M))
    found = finder.find(dim)
    assert finder.second_looks == 1 and abs(found["range"] - 0.8) < 0.04 and abs(found["bearing_deg"]) < 2
    assert fm.CardFinder(6).find(dim) is None


def test_flickering_card_still_steers():
    f = fm.Follower()
    settle(f, card(1.0, 0))
    f.step(None, -2, 0.15)
    assert f.step(card(1.0, +20), -2, 0.20)[1:] == (fm.POWER, -20.0)


def test_ultrasonic_beats_the_card():
    assert settle(fm.Follower(), card(1.0), dist=10)[:2] == ("blocked", 0)
    assert settle(fm.Follower(), card(1.0), dist=-2)[1] == fm.POWER


class World:
    """Fake car + camera: draws the card where a real camera would see it, and moves the car."""
    R_FULL, V, DT = 0.28, 0.258, 0.05

    def __init__(self, card_xy, card_id=7, height=0.15, frames=200, card_speed=0.0):
        self.x = self.y = self.h = self.t = 0.0
        self.card_xy, self.card_speed, self.height = np.array(card_xy, float), card_speed, height
        self.left, self.power, self.steer, self.events = frames, 0, 0.0, []
        m = cv2.aruco.generateImageMarker(DICT, card_id, 400)
        self.img = cv2.copyMakeBorder(m, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255)

    # car
    def forward(self, p): self.power = p; self.events.append(("forward", p))
    def stop(self): self.power = 0; self.events.append(("stop",))
    def set_dir_servo_angle(self, a): self.steer = a
    def get_distance(self): return -2

    # clock used by follow_me
    def time(self): return self.t

    # camera
    def capture_array(self):
        if self.left <= 0:
            raise KeyboardInterrupt
        self.left -= 1
        self.t += self.DT
        if self.power:
            curv = np.tan(np.radians(self.steer)) / (self.R_FULL * np.tan(np.radians(30)))
            self.h -= self.V * self.DT * curv                # servo + = right turn = heading down
            self.x += self.V * self.DT * np.cos(self.h)
            self.y += self.V * self.DT * np.sin(self.h)
        self.card_xy[0] += self.card_speed * self.DT
        dx, dy = self.card_xy - (self.x, self.y)
        fwd, lft = dx * np.cos(self.h) + dy * np.sin(self.h), -dx * np.sin(self.h) + dy * np.cos(self.h)
        t, s = np.radians(fm.TILT), 0.07 * 600 / 400 / 2      # half side incl. the white border
        px_pts = []
        for a, b in [(1, 1), (-1, 1), (-1, -1), (1, -1)]:     # corners: top-left, top-right, ...
            f, l, u = fwd, lft + a * s, self.height + b * s
            z, y_up = f * np.cos(t) + u * np.sin(t), u * np.cos(t) - f * np.sin(t)   # camera tilted UP by t
            if z < 0.05:
                return np.full((fm.SIZE[1], fm.SIZE[0], 3), 128, np.uint8)
            px_pts.append([fm.SIZE[0] / 2 - fm.F_PX * l / z, fm.SIZE[1] / 2 - fm.F_PX * y_up / z])
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [600, 0], [600, 600], [0, 600]]), np.float32(px_pts))
        img = cv2.warpPerspective(self.img, H, fm.SIZE, borderValue=128)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    def gap(self):
        return float(np.hypot(*(self.card_xy - (self.x, self.y))))


class QuietWatchdog:
    tripped = ""
    def __init__(self, px): pass
    def start(self): pass
    def kick(self): pass
    def disarm(self): pass


def drive(world, monkeypatch, **kw):
    monkeypatch.setattr(fm, "time", types.SimpleNamespace(time=world.time))
    monkeypatch.setattr(fm, "Watchdog", QuietWatchdog)       # simulated clock: the real one is tested below
    try:
        return fm.follow(world, world, 7, **kw)
    except KeyboardInterrupt:
        return "Ctrl+C"


def test_drives_to_a_card_off_to_the_side_and_stops(monkeypatch):
    for side in (+0.3, -0.3):
        w = World((1.2, side))
        drive(w, monkeypatch)
        assert 0.33 < w.gap() < 0.42 and w.power == 0 and np.sign(w.y) == np.sign(side)


def test_follows_a_card_that_walks_away(monkeypatch):
    w = World((0.8, 0.0), card_speed=0.15, frames=300)       # 15 s, card ends 3 m from the start
    drive(w, monkeypatch)
    assert 0.3 < w.gap() < 0.6 and w.x > 2.2


def test_ignores_other_cards_and_dry_run_never_drives(monkeypatch):
    for w, kw in ((World((1.0, 0.0), card_id=2, frames=40), {}), (World((1.0, 0.0), frames=40), {"dry_run": True})):
        drive(w, monkeypatch, **kw)
        assert not any(e[0] == "forward" for e in w.events) and w.events[-1] == ("stop",)


def test_quits_on_time_limit_and_when_nobody_holds_a_card(monkeypatch):
    assert "time limit" in drive(World((1.0, 0.0), frames=100), monkeypatch, max_s=2.0)
    assert "no card" in drive(World((1.0, 0.0), card_id=2, frames=500), monkeypatch)


def test_camera_hang_stops_the_motors_for_good():
    import time
    w = World((1.5, 0.0))
    real, n = w.capture_array, [0]

    def hang():
        n[0] += 1
        if n[0] == 10:
            assert w.power == fm.POWER                        # it was driving
            time.sleep(0.9)                                   # longer than the 0.5 s watchdog
            assert w.power == 0                               # stopped by the watchdog, not by the loop
        return real()
    w.capture_array = hang
    assert "watchdog" in fm.follow(w, w, 7) and w.power == 0


def test_watchdog_during_a_measurement_keeps_the_motors_off(monkeypatch):
    """It fires after the frame arrived but before the motor command: the car must not start again."""
    dogs = []

    class Dog(QuietWatchdog):
        def __init__(self, px): self.tripped = ""; dogs.append(self)
    w, n = World((1.0, 0.0), frames=40), [0]

    def slow_echo():
        n[0] += 1
        if n[0] == fm.SEEN_FRAMES:                           # the pass that would start the motors
            dogs[0].tripped = "watchdog: test"
        return -2
    w.get_distance = slow_echo
    monkeypatch.setattr(fm, "time", types.SimpleNamespace(time=w.time))
    monkeypatch.setattr(fm, "Watchdog", Dog)
    assert fm.follow(w, w, 7) == "watchdog: test"
    assert not any(e[0] == "forward" for e in w.events) and w.power == 0


def test_main_limits_the_exposure_and_logs_the_run(monkeypatch, tmp_path, capsys):
    w = World((1.0, 0.0), frames=40)
    w.set_cam_pan_angle = w.set_cam_tilt_angle = lambda a: None
    w.capture_metadata = lambda: {"ExposureTime": 4000, "AnalogueGain": 4.0}
    asked = []
    monkeypatch.setitem(sys.modules, "picarx", types.SimpleNamespace(Picarx=lambda: w))
    monkeypatch.setattr(fm, "open_camera", lambda **kw: asked.append(kw) or w)
    monkeypatch.setattr(fm, "__file__", str(tmp_path / "follow_me.py"))
    monkeypatch.setattr(sys, "argv", ["follow_me.py", "--skip-doctor"])
    fm.main()
    out = capsys.readouterr().out
    assert asked == [{"max_shutter_ms": fm.SHUTTER_MS}] and fm.SHUTTER_MS <= 4
    assert "exposure 4.0 ms" in out and "of 40 frames" in out and "STOP: Ctrl+C" in out
    assert len(list((tmp_path / "runs").glob("run-follow-*.csv"))) == 1 and w.power == 0


def test_finds_a_card_moving_as_fast_as_the_one_it_lost():
    """Dec 26: a real lost image had the card smeared by about 45 px at 8 ms. At SHUTTER_MS it smears less."""
    w = World((0.4, 0.0))
    gray = cv2.cvtColor(w.capture_array(), cv2.COLOR_BGR2GRAY).astype(np.float32)

    def smeared(ms):
        n = round(45 * ms / 8)
        return cv2.filter2D(gray * ms / 8, -1, np.ones((n, 1), np.float32) / n).astype(np.uint8)
    assert fm.CardFinder(7).find(smeared(8)) is None
    assert fm.CardFinder(7).find(smeared(fm.SHUTTER_MS)) is not None


def test_saves_an_image_when_the_card_is_lost(monkeypatch):
    w, lost = World((1.5, 0.0), frames=60), []
    real, n = w.capture_array, [0]

    def cover():
        n[0] += 1
        img = real()
        return img if n[0] < 10 else np.full_like(img, 128)
    w.capture_array = cover
    drive(w, monkeypatch, lost=lost)
    assert len(lost) == 1 and lost[0][1].shape == (fm.SIZE[1], fm.SIZE[0]) and w.power == 0
