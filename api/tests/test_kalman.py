"""Kalman filter tests. Run one group at a time, e.g.
    uv run pytest api/tests/test_kalman.py -k part1
"""
import numpy as np
import pytest

from api.scene.build_scene import load_scene
from api.sim.robot import Robot
from api.sim.scenarios import SCENARIOS
from api.sim.sensors import GnssSensor, Odometry, dead_reckon, hold_last

kalman = pytest.importorskip("api.sim.kalman")
SCENE = load_scene("sf")
I2 = np.eye(2)


# ---------- Part 1: the two moves (predict, update) on tiny numbers you can check by hand

def test_part1_predict_moves_by_u_and_grows_P():
    kf = kalman.KalmanFilter([0.0, 0.0], I2 * 1.0)
    kf.predict(I2, np.array([1.5, 0.0]), I2 * 0.1)
    assert np.allclose(kf.x, [1.5, 0.0])
    assert np.allclose(kf.P, I2 * 1.1)          # uncertainty only grows when you predict


def test_part1_equal_trust_meets_halfway():
    kf = kalman.KalmanFilter([0.0, 0.0], I2 * 4.0)
    kf.update(np.array([2.0, 0.0]), I2, I2 * 4.0)
    assert np.allclose(kf.x, [1.0, 0.0])        # belief and fix equally good -> halfway
    assert np.allclose(kf.P, I2 * 2.0)          # and you are more sure than either alone


def test_part1_noisy_fix_moves_you_a_little():
    kf = kalman.KalmanFilter([0.0, 0.0], I2 * 1.0)
    kf.update(np.array([10.0, 0.0]), I2, I2 * 9.0)
    assert np.allclose(kf.x, [1.0, 0.0])        # gain = 1 / (1 + 9) = 0.1


def test_part1_nan_fix_changes_nothing():
    kf = kalman.KalmanFilter([3.0, 4.0], I2 * 2.0)
    kf.update(np.array([np.nan, np.nan]), I2, I2 * 1.0)
    assert np.allclose(kf.x, [3.0, 4.0]) and np.allclose(kf.P, I2 * 2.0)


def test_part1_inputs_are_not_modified():
    x0, P0 = np.array([0.0, 0.0]), I2 * 4.0
    kf = kalman.KalmanFilter(x0, P0)
    kf.predict(I2, np.array([1.0, 1.0]), I2)
    kf.update(np.array([2.0, 2.0]), I2, I2)
    assert np.allclose(x0, 0) and np.allclose(P0, I2 * 4.0)   # copy x0 and P0 in __init__


# ---------- Part 2: run it along the route (track_2d)

def _run(traj, dt, scenario, seed, path=None):
    cfg = SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    t_fix, x_fix, y_fix = GnssSensor(**cfg["gnss"]).measure(traj, rng)
    speed, heading = Odometry(**cfg["odo"]).measure(traj, rng)
    return t_fix, x_fix, y_fix, speed, heading


def test_part2_perfect_sensors_track_truth():
    robot = Robot(SCENE["route"]); traj = robot.drive()
    t_fix, xf, yf, sp, hd = _run(traj, robot.dt, "perfect", 0)
    x, y, P = kalman.track_2d(traj.x[0], traj.y[0], traj.t, t_fix, xf, yf, sp, hd,
                              robot.dt, q=0.01, r=0.01)
    assert x.shape == traj.x.shape and P.shape == (len(traj.t), 2, 2)
    assert np.max(np.hypot(x - traj.x, y - traj.y)) < 0.2


def test_part2_no_fixes_equals_dead_reckoning():
    robot = Robot(SCENE["route"]); traj = robot.drive()
    t_fix, xf, yf, sp, hd = _run(traj, robot.dt, "urban_canyon", 1)
    xf[:], yf[:] = np.nan, np.nan               # GNSS never works
    x, y, P = kalman.track_2d(traj.x[0], traj.y[0], traj.t, t_fix, xf, yf, sp, hd,
                              robot.dt, q=0.02, r=12)
    x_dr, y_dr = dead_reckon(traj.x[0], traj.y[0], sp, hd, robot.dt)
    assert np.allclose(x, x_dr) and np.allclose(y, y_dr)
    assert np.all(np.diff(P[:, 0, 0]) > 0)     # only predicts, so P grows every step


def test_part2_P_grows_in_outage_and_shrinks_after():
    robot = Robot(SCENE["route"]); traj = robot.drive()
    t_fix, xf, yf, sp, hd = _run(traj, robot.dt, "outage_at_larkin", 2)
    # q, r big enough that P settles quickly (with tiny q it is still creeping up at 140 m)
    x, y, P = kalman.track_2d(traj.x[0], traj.y[0], traj.t, t_fix, xf, yf, sp, hd,
                              robot.dt, q=0.1, r=6)
    s = traj.speed * traj.t
    var = P[:, 0, 0] + P[:, 1, 1]
    before, end, after = (np.argmax(s >= m) for m in (99, 140, 160))
    assert var[end] > var[before]               # no fixes -> less sure
    assert var[after] < var[end]                # fixes are back -> more sure
    assert np.allclose(P, np.transpose(P, (0, 2, 1)))   # P stays symmetric


def test_part2_beats_raw_gnss_in_urban_canyon():
    robot = Robot(SCENE["route"]); traj = robot.drive()
    n = int(140 / (robot.speed_mps * robot.dt))     # first 140 m, up to Larkin
    err_kf, err_gnss = [], []
    for seed in range(20):
        t_fix, xf, yf, sp, hd = _run(traj, robot.dt, "urban_canyon", seed)
        x, y, _ = kalman.track_2d(traj.x[0], traj.y[0], traj.t, t_fix, xf, yf, sp, hd,
                                  robot.dt, q=0.02, r=12)
        xg, yg = hold_last(t_fix, xf, traj.t), hold_last(t_fix, yf, traj.t)
        err_kf.append(np.hypot(x - traj.x, y - traj.y)[:n].mean())
        err_gnss.append(np.hypot(xg - traj.x, yg - traj.y)[:n].mean())
    assert np.mean(err_kf) < 0.6 * np.mean(err_gnss)


# ---------- Part 3: learn the robot's biases (track_bias)

def _biased_odometry(traj, scale=0.02, gyro_dps=0.05):
    """A robot whose wheels read 2% fast and whose gyro drifts 0.05 deg/s (known answers)."""
    return traj.speed * (1 + scale), traj.heading + np.radians(gyro_dps) * traj.t


@pytest.mark.xfail(strict=True, reason="bias-estimating filter (track_bias) in progress")
def test_part3_perfect_sensors_track_truth():
    robot = Robot(SCENE["route"]); traj = robot.drive()
    t_fix, xf, yf, sp, hd = _run(traj, robot.dt, "perfect", 0)
    x, y, P, b = kalman.track_bias(traj.x[0], traj.y[0], traj.t, t_fix, xf, yf, sp, hd,
                                   robot.dt, q=0.01, r=0.01)
    assert b.shape == (len(traj.t), 2)
    assert np.max(np.hypot(x - traj.x, y - traj.y)) < 0.2


@pytest.mark.xfail(strict=True, reason="bias-estimating filter (track_bias) in progress")
def test_part3_learns_the_biases():
    robot = Robot(SCENE["route"]); traj = robot.drive()
    rng = np.random.default_rng(3)
    t_fix, xf, yf = GnssSensor(**SCENARIOS["urban_canyon"]["gnss"]).measure(traj, rng)
    sp, hd = _biased_odometry(traj)
    x, y, P, b = kalman.track_bias(traj.x[0], traj.y[0], traj.t, t_fix, xf, yf, sp, hd,
                                   robot.dt, q=0.006, r=18)
    k_end, c_end = b[-1]
    assert abs(k_end - (1 / 1.02 - 1)) < 0.006            # speed correction ~ -2%
    assert abs(np.degrees(c_end) - 0.05) < 0.015           # gyro bias ~ 0.05 deg/s


@pytest.mark.xfail(strict=True, reason="bias-estimating filter (track_bias) in progress")
def test_part3_full_route_beats_raw_gnss():
    robot = Robot(SCENE["route"]); traj = robot.drive()
    rms_kf, rms_gnss = [], []
    for seed in range(5):
        t_fix, xf, yf, sp, hd = _run(traj, robot.dt, "urban_canyon", seed)
        x, y, _, _ = kalman.track_bias(traj.x[0], traj.y[0], traj.t, t_fix, xf, yf, sp, hd,
                                       robot.dt, q=0.006, r=18)
        xg, yg = hold_last(t_fix, xf, traj.t), hold_last(t_fix, yf, traj.t)
        rms_kf.append(np.sqrt(np.mean((x - traj.x) ** 2 + (y - traj.y) ** 2)))
        rms_gnss.append(np.sqrt(np.mean((xg - traj.x) ** 2 + (yg - traj.y) ** 2)))
    assert np.mean(rms_kf) < 0.6 * np.mean(rms_gnss)