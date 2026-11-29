"""Step 2: drive the route, fake the sensors, look at the Larkin turn.

Run from the repo root:
    uv run python -m api.sim.run_once                  # plot + Monte Carlo table
    uv run python -m api.sim.run_once outage_at_larkin # plot a different scenario
"""
import sys

import matplotlib.pyplot as plt
import numpy as np

from api.scene.build_scene import load_scene
from api.scene.cities import ROOT
from api.sim.larkin import LarkinTurn
from api.sim.robot import Robot
from api.sim.scenarios import SCENARIOS
from api.sim.sensors import GnssSensor, Odometry, dead_reckon, hold_last
from api.sim.kalman import track_2d

# Filter tuning (see Part 4). r is set per scenario as a multiple of the GNSS sigma.
KF_2D = dict(q=0.02, r_per_sigma=2.0)
# filter tuning tests
#KF_2D = dict(q=0.006, r_per_sigma=1.0) # trust odo
#KF_2D = dict(q=0.2, r_per_sigma=1.0)

def simulate(robot, traj, scenario, seed):
    """One run: GNSS fixes, odometry, and the position beliefs we have so far."""
    rng = np.random.default_rng(seed)
    cfg = SCENARIOS[scenario]
    t_fix, x_fix, y_fix = GnssSensor(**cfg["gnss"]).measure(traj, rng)
    speed, heading = Odometry(**cfg["odo"]).measure(traj, rng)
    x_dr, y_dr = dead_reckon(traj.x[0], traj.y[0], speed, heading, robot.dt)
    # Raw-GNSS belief: keep believing the last fix until the next one arrives.
    x_gnss, y_gnss = hold_last(t_fix, x_fix, traj.t), hold_last(t_fix, y_fix, traj.t)
    # Kalman belief. sigma floor of 0.1 m so the perfect scenario doesn't get r = 0.
    sigma = max(cfg["gnss"]["sigma_m"], 0.1)
    args = (traj.x[0], traj.y[0], traj.t, t_fix, x_fix, y_fix, speed, heading, robot.dt)
    x_kf, y_kf, P_kf = track_2d(*args, q=KF_2D["q"], r=KF_2D["r_per_sigma"] * sigma)
    return dict(fixes=(x_fix, y_fix), gnss=(x_gnss, y_gnss), dr=(x_dr, y_dr),
                kf=(x_kf, y_kf), P_kf=P_kf)


def monte_carlo(turn, runs=500):
    # Only the Larkin turn matters, so drive the "straight on" path: the route up to the
    # corner, then straight along Broadway. Also ~8x faster than the whole route.
    robot = Robot(turn.straight_on_path())
    traj = robot.drive()
    print(f"\nLarkin corner at {turn.s_turn:.0f} m along the route; "
          f"room for error: {turn.margin:.1f} m; {runs} runs per scenario")
    print(f"{'scenario':<18}{'belief':<9}{'miss %':>8}{'median late (m)':>17}{'early > 5 m %':>15}")
    for name in SCENARIOS:
        late = {"gnss": [], "dr": [], "kf": []}
        for seed in range(runs):
            r = simulate(robot, traj, name, seed)
            for b in late:
                late[b].append(turn.lateness(traj.t, traj.x, traj.y, *r[b], robot.speed_mps))
        for b, v in late.items():
            v = np.array(v)
            print(f"{name:<18}{b:<9}{100 * np.mean(v > turn.margin):>8.1f}"
                  f"{np.median(v):>17.2f}{100 * np.mean(v < -5):>15.1f}")


def plot(scene, robot, turn, scenario, seed=0):
    traj = robot.drive()
    r = simulate(robot, traj, scenario, seed)
    cx, cy = turn.corner
    fig, ax = plt.subplots(figsize=(8, 8))
    x, y = scene["no_return"].exterior.xy
    ax.fill(x, y, color="tab:orange", alpha=0.35, label="No-return zone")
    ax.plot(*robot.truth_path.xy, color="black", lw=2, label="Truth path (your route)")
    ax.plot(*r["dr"], color="tab:blue", lw=1.5, label="Dead reckoning (odometry only)")
    ax.scatter(*r["fixes"], s=18, color="tab:red", zorder=3, label="Raw GNSS fixes")
    ax.plot(*r["kf"], color="tab:green", lw=2, label="Kalman filter (2-state)")
    ax.plot(cx, cy, "k*", ms=14, zorder=4, label="Larkin turn point")
    ax.set_xlim(cx - 60, cx + 40)
    ax.set_ylim(cy - 60, cy + 40)
    ax.set_aspect("equal")
    ax.set_title(f"Larkin turn, scenario '{scenario}', seed {seed}")
    ax.set_xlabel("Easting (m), EPSG:32610")
    ax.set_ylabel("Northing (m)")
    ax.legend(loc="lower left")
    out = ROOT / "app" / "public" / "media" / f"step3_larkin_{scenario}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


def full_route(robot, scenario, runs=20):
    """Whole 1,280 m route: RMS position error of each belief. DR's problem is drift, so this
    is where a filter that can't learn biases gets caught out."""
    traj = robot.drive()
    rms = {"gnss": [], "dr": [], "kf": []}
    for seed in range(runs):
        r = simulate(robot, traj, scenario, seed)
        for b in rms:
            x, y = r[b]
            rms[b].append(np.sqrt(np.nanmean((x - traj.x) ** 2 + (y - traj.y) ** 2)))
    print(f"\nFull route, '{scenario}', {runs} runs: RMS position error (m)")
    for b, v in rms.items():
        print(f"  {b:<9}{np.mean(v):>7.1f}")


def main():
    scenario = sys.argv[1] if len(sys.argv) > 1 else "urban_canyon"
    scene = load_scene("sf")
    robot = Robot(scene["route"])
    turn = LarkinTurn(scene["route"], scene["no_return"])
    print(f"Route {robot.truth_path.length:,.0f} m, {robot.truth_path.length / robot.speed_mps / 60:.1f} min "
          f"at {robot.speed_mps} m/s; smoothing: {len(robot.truth_path.coords)} -> "
          f"{len(robot.steer_path.coords)} vertices")
    plot(scene, robot, turn, scenario)
    monte_carlo(turn)


if __name__ == "__main__":
    main()
