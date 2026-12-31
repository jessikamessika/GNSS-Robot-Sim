"""Tests for landmarks.py. No camera needed.
Run one group at a time while you work:
    python -m pytest demo/test_landmarks.py -k part2a     (landmark_fix)
    python -m pytest demo/test_landmarks.py -k part2b     (fix_noise)
    python -m pytest demo/test_landmarks.py -k part2c     (fuse_markers)
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, for api.sim.kalman
from api.sim.kalman import KalmanFilter                          # noqa: E402
from landmarks import landmark_fix, fix_noise, fuse_markers, rotation, SIGMA_PX_NORMAL  # noqa: E402

F_PX, SIDE_M = 900.0, 0.07


def obs(forward, left, marker_id=0):
    """A fake measure() result."""
    return {"id": marker_id, "forward": forward, "left": left,
            "range": float(np.hypot(forward, left)),
            "bearing_deg": float(np.degrees(np.arctan2(left, forward)))}


# ---------- Part 2a: landmark_fix ----------
MARKER = np.array([2.0, 1.0])


def test_part2a_heading_0():
    # facing +x: marker 1 m ahead and 0.5 m left means camera is at marker - (1, 0.5)
    assert np.allclose(landmark_fix(obs(1.0, 0.5), MARKER, 0.0), [1.0, 0.5])


def test_part2a_heading_90():
    # facing +y: "ahead" is +y on the map, "left" is -x
    assert np.allclose(landmark_fix(obs(1.0, 0.5), MARKER, np.pi / 2), [2.5, 0.0])


def test_part2a_heading_180():
    assert np.allclose(landmark_fix(obs(1.0, 0.5), MARKER, np.pi), [3.0, 1.5])


def test_part2a_heading_minus_90():
    assert np.allclose(landmark_fix(obs(1.0, 0.5), MARKER, -np.pi / 2), [1.5, 2.0])


def test_part2a_round_trip():
    # put a camera anywhere, compute what it would see, and get the camera back
    rng = np.random.default_rng(0)
    for _ in range(20):
        cam, heading = rng.uniform(0, 2, 2), rng.uniform(-np.pi, np.pi)
        fwd, left = rotation(-heading) @ (MARKER - cam)      # map offset -> robot frame
        assert np.allclose(landmark_fix(obs(fwd, left), MARKER, heading), cam)


def test_part2a_returns_shape_2_and_accepts_lists():
    z = landmark_fix(obs(1.0, 0.0), [2.0, 1.0], 0.0)
    assert np.shape(z) == (2,)


# ---------- Part 2b: fix_noise ----------
def sig(R, direction):
    """1-sigma of R along a unit direction (metres)."""
    d = np.asarray(direction, float)
    return float(np.sqrt(d @ R @ d))


def test_part2b_shape_and_symmetric():
    R = fix_noise(obs(1.0, 0.3), 0.7, F_PX, SIDE_M)
    assert R.shape == (2, 2)
    assert np.allclose(R, R.T)
    assert np.all(np.linalg.eigvalsh(R) > 0)


def test_part2b_straight_ahead_numbers():
    # heading 0, marker 1 m straight ahead: along-sight = range error, across = angle error
    R = fix_noise(obs(1.0, 0.0), 0.0, F_PX, SIDE_M, sigma_px=0.5, sigma_angle_deg=2.0)
    assert sig(R, [1, 0]) == pytest.approx(1.0**2 * 0.5 / (F_PX * SIDE_M), rel=1e-6)
    assert sig(R, [0, 1]) == pytest.approx(1.0 * np.radians(2.0), rel=1e-6)
    assert abs(R[0, 1]) < 1e-12


def test_part2b_range_error_grows_with_range_squared():
    near = fix_noise(obs(1.0, 0.0), 0.0, F_PX, SIDE_M)
    far = fix_noise(obs(2.0, 0.0), 0.0, F_PX, SIDE_M)
    assert sig(far, [1, 0]) == pytest.approx(4 * sig(near, [1, 0]))   # along: x4
    assert sig(far, [0, 1]) == pytest.approx(2 * sig(near, [0, 1]))   # across: x2


def test_part2b_ellipse_turns_with_heading():
    a = fix_noise(obs(1.5, 0.0), 0.0, F_PX, SIDE_M)
    b = fix_noise(obs(1.5, 0.0), np.pi / 2, F_PX, SIDE_M)
    assert sig(b, [0, 1]) == pytest.approx(sig(a, [1, 0]))   # along-sight is now +y
    assert sig(b, [1, 0]) == pytest.approx(sig(a, [0, 1]))


def test_part2b_ellipse_points_at_the_marker_not_straight_ahead():
    # heading 0, marker 45 deg to the left: the long-range axis lies along (1, 1)/sqrt2
    R = fix_noise(obs(1.0, 1.0), 0.0, F_PX, SIDE_M)
    r = np.hypot(1, 1)
    along = np.array([1, 1]) / np.sqrt(2)
    assert sig(R, along) == pytest.approx(r**2 * SIGMA_PX_NORMAL / (F_PX * SIDE_M), rel=1e-6)


# ---------- Part 2c: fuse_markers ----------
MAP = {0: np.array([2.0, 1.0]), 1: np.array([2.0, -1.0])}


def fresh_kf():
    return KalmanFilter([0.0, 0.0], np.eye(2) * 0.5**2)


def test_part2c_one_marker_pulls_estimate_to_fix():
    kf = fresh_kf()
    used = fuse_markers(kf, [obs(1.0, 0.0, 0)], MAP, 0.0, F_PX, SIDE_M)   # true camera (1, 1)
    assert used == [0]
    assert np.allclose(kf.x, [1.0, 1.0], atol=0.02)      # 4 px at 1 m = 4.7 cm along-sight doubt (Dec 30)
    assert np.trace(kf.P) < 0.01


def test_part2c_unknown_id_is_ignored():
    kf = fresh_kf()
    used = fuse_markers(kf, [obs(1.0, 0.0, 9)], MAP, 0.0, F_PX, SIDE_M)
    assert used == []
    assert np.allclose(kf.x, [0, 0]) and np.allclose(kf.P, np.eye(2) * 0.25)


def test_part2c_two_markers_beat_one():
    one, two = fresh_kf(), fresh_kf()
    cam = np.array([1.0, 0.0])
    o0 = obs(*(MAP[0] - cam), 0)
    o1 = obs(*(MAP[1] - cam), 1)
    fuse_markers(one, [o0], MAP, 0.0, F_PX, SIDE_M)
    fuse_markers(two, [o0, o1], MAP, 0.0, F_PX, SIDE_M)
    assert np.allclose(two.x, cam, atol=0.01)
    assert np.linalg.det(two.P) < np.linalg.det(one.P)


def test_part2c_no_markers_changes_nothing():
    kf = fresh_kf()
    assert fuse_markers(kf, [], MAP, 0.0, F_PX, SIDE_M) == []
    assert np.allclose(kf.x, [0, 0])


def test_fix_noise_sigma_px_by_sighting_kind():
    """Dec 30 replay: single fixes scatter like 4 px (normal) and 5 px (fainter-edge look), not 0.5."""
    import landmarks
    assert landmarks.SIGMA_PX_NORMAL == 4.0 and landmarks.SIGMA_PX_FAINT == 5.0
    o = obs(0.4, 0.0)
    normal = fix_noise(o, 0.0, F_PX, SIDE_M)
    faint = fix_noise(dict(o, faint=True), 0.0, F_PX, SIDE_M)
    assert np.allclose(normal, fix_noise(o, 0.0, F_PX, SIDE_M, sigma_px=4.0))
    assert np.allclose(faint, fix_noise(o, 0.0, F_PX, SIDE_M, sigma_px=5.0))
