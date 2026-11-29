import numpy as np

from api.scene.build_scene import load_scene
from api.sim.larkin import LarkinTurn
from api.sim.robot import Robot
from api.sim.sensors import GnssSensor, Odometry, dead_reckon

SCENE = load_scene("sf")


def test_smoothing_stays_within_half_a_metre():
    robot = Robot(SCENE["route"], smooth_m=0.5)
    assert robot.truth_path.hausdorff_distance(robot.steer_path) <= 0.5 + 1e-6


def test_perfect_sensors_reproduce_truth():
    robot = Robot(SCENE["route"])
    traj = robot.drive()
    rng = np.random.default_rng(0)
    t, x, y = GnssSensor(sigma_m=0.0, rate_hz=10).measure(traj, rng)
    assert np.allclose(x, traj.x) and np.allclose(y, traj.y)
    speed, heading = Odometry().measure(traj, rng)
    x_dr, y_dr = dead_reckon(traj.x[0], traj.y[0], speed, heading, robot.dt)
    # Euler integration cuts each corner by < 1 time step (0.15 m), so allow 0.2 m.
    assert np.max(np.hypot(x_dr - traj.x, y_dr - traj.y)) < 0.2


def test_rate_and_outage():
    traj = Robot(SCENE["route"]).drive()
    rng = np.random.default_rng(0)
    t, x, _ = GnssSensor(rate_hz=1, outages_m=[(100, 140)]).measure(traj, rng)
    assert np.allclose(np.diff(t), 1.0)
    driven = traj.speed[0] * t
    assert np.all(np.isnan(x[(driven >= 100) & (driven <= 140)]))
    assert np.all(np.isfinite(x[driven < 100]))


def test_same_seed_same_result():
    traj = Robot(SCENE["route"]).drive()
    a = GnssSensor(sigma_m=5, tau_s=10).measure(traj, np.random.default_rng(42))
    b = GnssSensor(sigma_m=5, tau_s=10).measure(traj, np.random.default_rng(42))
    assert np.array_equal(a[1], b[1])


def test_larkin_corner_and_margin():
    turn = LarkinTurn(SCENE["route"], SCENE["no_return"])
    assert 130 < turn.s_turn < 150       # ~139 m along the route
    assert 2.3 < turn.margin < 4.3  # 3.28 m: zone redrawn at 7 decimals, west corner at the east edge of the Larkin crosswalk
    assert turn.u[0] > 0.9               # Broadway runs roughly east here
