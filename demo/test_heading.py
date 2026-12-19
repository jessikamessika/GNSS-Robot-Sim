"""Tests for heading.py. Run: python3 -m pytest demo/test_heading.py -q"""
import numpy as np
import pytest

from heading import HeadingTracker, wrap_angle, heading_from_two_markers, predict_drive


def test_wrap_angle():
    assert wrap_angle(np.radians(350)) == pytest.approx(np.radians(-10))
    assert wrap_angle(np.radians(-190)) == pytest.approx(np.radians(170))
    assert wrap_angle(0.3) == pytest.approx(0.3)


def test_predict_integrates_rate_minus_bias():
    t = HeadingTracker(heading0=0.0)
    t.calibrate_bias([0.01, 0.01, 0.01])        # gyro reads 0.01 rad/s when still
    for _ in range(100):                        # 1 s at 100 Hz, turning at 0.5 rad/s
        t.predict(0.51, 0.01)
    assert t.h == pytest.approx(0.5, abs=1e-9)


def test_predict_wraps_past_180():
    t = HeadingTracker(heading0=np.radians(170))
    t.predict(np.radians(20), 1.0)
    assert t.h == pytest.approx(np.radians(-170))


def test_variance_grows_with_time_not_steps():
    a, b = HeadingTracker(q_deg2_per_s=0.1), HeadingTracker(q_deg2_per_s=0.1)
    for _ in range(10):
        a.predict(0.0, 0.1)                     # 10 steps of 0.1 s
    for _ in range(30):
        b.predict(0.0, 1 / 30)                  # 30 steps of 1/30 s
    assert a.var == pytest.approx(b.var)
    assert a.var > np.radians(1.0) ** 2         # grew from the start value


def test_update_equal_trust_lands_halfway():
    t = HeadingTracker(heading0=0.0, sigma0_deg=2.0)
    t.update(np.radians(10), np.radians(2.0) ** 2)
    assert np.degrees(t.h) == pytest.approx(5.0)
    assert t.sigma_deg == pytest.approx(2.0 / np.sqrt(2))


def test_update_uses_wrapped_innovation():
    t = HeadingTracker(heading0=np.radians(-179), sigma0_deg=2.0)
    t.update(np.radians(179), np.radians(2.0) ** 2)
    # 179 and -179 are 2 deg apart, so halfway is 180 deg (= -180), not 0
    assert abs(wrap_angle(t.h - np.pi)) < 1e-9


def test_two_markers_heading_0():
    # Car faces +x. Markers at (1.0, 0.4) and (1.2, 0.4); car at (0.5, 0.2).
    a = {"forward": 0.5, "left": 0.2}
    b = {"forward": 0.7, "left": 0.2}
    assert heading_from_two_markers(a, b, [1.0, 0.4], [1.2, 0.4]) == pytest.approx(0.0)


def test_two_markers_heading_90():
    # Car faces +y: the map line a->b (pointing +x) looks like it points RIGHT (-left).
    a = {"forward": 0.3, "left": 0.1}
    b = {"forward": 0.3, "left": -0.1}
    assert np.degrees(heading_from_two_markers(a, b, [0, 0], [0.2, 0])) == pytest.approx(90.0)


class _KF:  # stand-in for KalmanFilter: records what predict got
    def __init__(self):
        self.x, self.P = np.zeros(2), np.zeros((2, 2))

    def predict(self, F, u, Q):
        self.x = F @ self.x + u
        self.P = F @ self.P @ F.T + Q


def test_predict_drive_moves_along_heading():
    kf, t = _KF(), HeadingTracker(heading0=np.pi / 2, sigma0_deg=0.0)
    predict_drive(kf, speed=0.2, tracker=t, dt=0.5, q=0.0)
    assert kf.x == pytest.approx([0.0, 0.1], abs=1e-12)


def test_predict_drive_heading_error_spreads_sideways():
    kf, t = _KF(), HeadingTracker(heading0=0.0, sigma0_deg=5.0)
    predict_drive(kf, speed=1.0, tracker=t, dt=1.0, q=0.0)
    # facing +x: heading error spreads the position in y, not in x
    assert kf.P[0, 0] == pytest.approx(0.0, abs=1e-12)
    assert np.sqrt(kf.P[1, 1]) == pytest.approx(1.0 * np.radians(5.0))
