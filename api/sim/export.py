"""Export one sim run to CSV for the ROS 2 bridge. Pure Python, no ROS imports.

Run from the repo root:
    uv run python -m api.sim.export                      # urban_canyon, seed 0
    uv run python -m api.sim.export outage_at_larkin 3   # other scenario / seed
"""
import sys

import numpy as np
from pyproj import Transformer

from api.scene.build_scene import load_scene
from api.scene.cities import ROOT
from api.sim.robot import Robot
from api.sim.scenarios import SCENARIOS
from api.sim.sensors import GnssSensor, Odometry


def export(scenario="urban_canyon", seed=0):
    # Same steps, same order as simulate() in run_once, so seed N here = seed N there.
    robot = Robot(load_scene("sf")["route"])
    traj = robot.drive()
    rng = np.random.default_rng(seed)
    cfg = SCENARIOS[scenario]
    t_fix, x_fix, y_fix = GnssSensor(**cfg["gnss"]).measure(traj, rng)
    speed, heading = Odometry(**cfg["odo"]).measure(traj, rng)

    out = ROOT / "ros2_ws" / "data" / f"{scenario}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)

    # GNSS: one row per fix (1 or 10 Hz). Outage rows stay in, as nan.
    # Real receivers report lat/lon (WGS84), so we do too. UTM kept for offline analysis.
    lon, lat = Transformer.from_crs(32610, 4326, always_xy=True).transform(x_fix, y_fix)
    sigma = np.full(len(t_fix), cfg["gnss"]["sigma_m"])
    np.savetxt(out / "gnss.csv", np.column_stack([t_fix, lat, lon, x_fix, y_fix, sigma]),
               delimiter=",", fmt=["%.3f", "%.8f", "%.8f", "%.3f", "%.3f", "%.3f"],
               comments="", header="t_s,lat_deg,lon_deg,easting_m,northing_m,sigma_m")

    # Odometry: what the wheels + gyro report, one row per 0.1 s step.
    # Heading in radians, 0 = east, counter-clockwise positive.
    np.savetxt(out / "odom.csv", np.column_stack([traj.t, speed, heading]),
               delimiter=",", fmt="%.4f", comments="",
               header="t_s,speed_mps,heading_rad")

    # Truth: never published to ROS, only read by offline analysis.
    np.savetxt(out / "truth.csv", np.column_stack([traj.t, traj.x, traj.y]),
               delimiter=",", fmt="%.4f", comments="",
               header="t_s,true_easting_m,true_northing_m")
    print(f"Saved {len(t_fix)} fixes, {len(traj.t)} odometry rows and truth to {out}")


if __name__ == "__main__":
    scenario = sys.argv[1] if len(sys.argv) > 1 else "urban_canyon"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    export(scenario, seed)
