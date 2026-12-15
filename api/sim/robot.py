"""A robot that drives the detour at a constant speed.

Two copies of the route:
- truth_path: the hand-digitized sidewalk route, untouched. All errors are measured against it
  (and it is the Phase 1 truth path).
- steer_path: a simplified copy (Douglas-Peucker, 0.5 m) that the robot actually drives.
  It drops the tiny curb-ramp vertices so heading doesn't twitch, and never strays
  more than ~0.5 m from truth_path.
"""
from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString


@dataclass
class Trajectory:
    """What really happened, one row per time step (UTM metres, radians)."""
    t: np.ndarray        # seconds
    x: np.ndarray        # easting
    y: np.ndarray        # northing
    heading: np.ndarray  # radians, 0 = east, counter-clockwise positive
    speed: np.ndarray    # m/s


class Robot:
    def __init__(self, route: LineString, speed_mps: float = 1.5, dt: float = 0.1,
                 smooth_m: float = 0.5):
        self.truth_path = route
        self.steer_path = route.simplify(smooth_m)
        self.speed_mps = speed_mps
        self.dt = dt

    def drive(self) -> Trajectory:
        """Follow steer_path from start to end at constant speed."""
        path = self.steer_path
        n = int(path.length / (self.speed_mps * self.dt)) + 1
        t = np.arange(n) * self.dt
        s = np.minimum(t * self.speed_mps, path.length)    # distance driven so far
        pts = [path.interpolate(d) for d in s]
        x = np.array([p.x for p in pts])
        y = np.array([p.y for p in pts])
        # Heading = direction of the steer_path segment the robot is on.
        ahead = [path.interpolate(min(d + 0.01, path.length)) for d in s]
        heading = np.arctan2([a.y for a in ahead] - y, [a.x for a in ahead] - x)
        heading[-1] = heading[-2]
        speed = np.full(n, self.speed_mps)
        return Trajectory(t, x, y, heading, speed)
