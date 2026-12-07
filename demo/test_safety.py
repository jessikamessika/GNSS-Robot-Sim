"""Tests for Part 3 (safety.py). No camera needed.
    python -m pytest demo/test_safety.py -k part3a     (predict_still)
    python -m pytest demo/test_safety.py -k part3b     (safety_radius)
    python -m pytest demo/test_safety.py -k part3c     (must_stop)
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, for api.sim.kalman
from api.sim.kalman import KalmanFilter                          # noqa: E402
from safety import predict_still, safety_radius, must_stop      # noqa: E402

ZONE = [[0.70, 0.0], [0.85, 0.0], [0.85, 0.8], [0.70, 0.8]]


# ---------- Part 3a: predict_still ----------
def test_part3a_position_does_not_move():
    kf = KalmanFilter([0.2, 0.4], np.eye(2) * 0.01)
    predict_still(kf, dt=0.1, q=0.1)
    assert np.allclose(kf.x, [0.2, 0.4])


def test_part3a_variance_grows_by_q_squared_dt():
    kf = KalmanFilter([0.0, 0.0], np.zeros((2, 2)))
    predict_still(kf, dt=0.5, q=0.1)
    assert np.allclose(kf.P, np.eye(2) * 0.1**2 * 0.5)


def test_part3a_same_growth_at_any_frame_rate():
    slow = KalmanFilter([0, 0], np.zeros((2, 2)))
    fast = KalmanFilter([0, 0], np.zeros((2, 2)))
    predict_still(slow, dt=1.0, q=0.1)            # 1 frame per second
    for _ in range(30):
        predict_still(fast, dt=1 / 30, q=0.1)     # 30 frames per second
    assert np.allclose(slow.P, fast.P)


# ---------- Part 3b: safety_radius ----------
def test_part3b_round_ellipse():
    assert safety_radius(np.eye(2) * 0.1**2, k=3.0) == pytest.approx(0.3)


def test_part3b_uses_the_long_axis():
    assert safety_radius(np.diag([0.01, 0.04]), k=3.0) == pytest.approx(0.6)


def test_part3b_tilted_ellipse():
    P = np.array([[0.05, 0.03], [0.03, 0.05]])     # long axis along (1, 1), variance 0.08
    assert safety_radius(P, k=3.0) == pytest.approx(3 * np.sqrt(0.08))


def test_part3b_never_below_floor():
    assert safety_radius(np.eye(2) * 1e-8, k=3.0, floor_m=0.02) == pytest.approx(0.02)


# ---------- Part 3c: must_stop ----------
def test_part3c_far_and_sure_keeps_going():
    stop, r = must_stop([0.3, 0.4], np.eye(2) * 0.02**2, ZONE)
    assert not stop
    assert r == pytest.approx(0.06)


def test_part3c_close_and_sure_stops():
    stop, _ = must_stop([0.66, 0.4], np.eye(2) * 0.02**2, ZONE)
    assert stop


def test_part3c_same_place_unsure_stops():
    # the "cover the markers" moment: same position, bigger ellipse -> stop earlier
    sure, _ = must_stop([0.5, 0.4], np.eye(2) * 0.02**2, ZONE)
    unsure, _ = must_stop([0.5, 0.4], np.eye(2) * 0.08**2, ZONE)
    assert not sure and unsure


def test_part3c_inside_zone_stops():
    stop, _ = must_stop([0.75, 0.4], np.eye(2) * 0.01**2, ZONE)
    assert stop
