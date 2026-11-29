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


def simulate(robot, traj, scenario, seed):
    """One run: GNSS fixes, odometry, and the two position beliefs we have so far."""
    rng = np.random.default_rng(seed)
    cfg = SCENARIOS[scenario]
    t_fix, x_fix, y_fix = GnssSensor(**cfg["gnss"]).measure(traj, rng)
    speed, heading = Odometry(**cfg["odo"]).measure(traj, rng)
    x_dr, y_dr = dead_reckon(traj.x[0], traj.y[0], speed, heading, robot.dt)
    # Raw-GNSS belief: keep believing the last fix until the next one arrives.
    x_gnss, y_gnss = hold_last(t_fix, x_fix, traj.t), hold_last(t_fix, y_fix, traj.t)
    return dict(fixes=(x_fix, y_fix), gnss=(x_gnss, y_gnss), dr=(x_dr, y_dr))


def monte_carlo(turn, runs=500):
    # Only the Larkin turn matters, so drive the "straight on" path: the route up to the
    # corner, then straight along Broadway. Also ~8x faster than the whole route.
    robot = Robot(turn.straight_on_path())
    traj = robot.drive()
    print(f"\nLarkin corner at {turn.s_turn:.0f} m along the route; "
          f"room for error: {turn.margin:.1f} m; {runs} runs per scenario")
    print(f"{'scenario':<18}{'belief':<8}{'miss %':>8}{'median late (m)':>17}{'early > 5 m %':>15}")
    for name in SCENARIOS:
        late = {"gnss": [], "dr": []}
        for seed in range(runs):
            r = simulate(robot, traj, name, seed)
            for b in late:
                late[b].append(turn.lateness(traj.t, traj.x, traj.y, *r[b], robot.speed_mps))
        for b, v in late.items():
            v = np.array(v)
            print(f"{name:<18}{b:<8}{100 * np.mean(v > turn.margin):>8.1f}"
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
    ax.plot(cx, cy, "k*", ms=14, zorder=4, label="Larkin turn point")
    ax.set_xlim(cx - 60, cx + 40)
    ax.set_ylim(cy - 60, cy + 40)
    ax.set_aspect("equal")
    ax.set_title(f"Larkin turn, scenario '{scenario}', seed {seed}")
    ax.set_xlabel("Easting (m), EPSG:32610")
    ax.set_ylabel("Northing (m)")
    ax.legend(loc="lower left")
    out = ROOT / "app" / "public" / "media" / f"step2_larkin_{scenario}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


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
