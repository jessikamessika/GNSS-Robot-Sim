"""Part 2: turn one marker observation into a position fix on the map (a resection).

Map frame:   x along the mat's long edge, y along the short edge, metres, origin = one corner.
Robot frame: forward / left, metres (same as measure() in markers.py).
heading:     radians, the direction the camera faces, measured from the map's +x axis,
             counter-clockwise positive (0 = facing +x, pi/2 = facing +y).
"""
import json
from pathlib import Path

import numpy as np


def load_marker_map(path=Path(__file__).parent / "marker_map.json"):
    """{"0": [x, y], ...} on disk -> {0: np.array([x, y]), ...}. (Plumbing, given.)"""
    with open(path) as f:
        return {int(k): np.array(v, dtype=float) for k, v in json.load(f).items()}


def rotation(theta):
    """2x2 matrix that turns a vector counter-clockwise by theta radians. (Given.)"""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def landmark_fix(obs, marker_xy, heading):
    """Where is the camera on the map?

    obs:       one dict from measure() (uses obs["forward"], obs["left"])
    marker_xy: the marker's surveyed map position, [x, y] (list or array)
    heading:   radians (see top of file)
    Returns np.array([x, y]) of the camera, shape (2,).
    """
    # TODO 1: put forward and left into one robot-frame vector
    robot_offset = np.array([obs["forward"], obs["left"]])
    # TODO 2: turn it into a map-frame offset with rotation(heading)
    map_offset = rotation(heading) @ robot_offset
    # TODO 3: camera = marker - offset   (np.asarray(marker_xy, float) handles lists)
    return np.asarray(marker_xy, float) - map_offset



def fix_noise(obs, heading, f_px, side_m, sigma_px=0.5, sigma_angle_deg=2.0):
    """R for this fix: a 2x2 covariance in the MAP frame, in m^2.

    Build it in the "line of sight" frame first, where the two errors don't mix:
      along the line of sight:  sigma_along  = range error from the marker's pixel size
                                (your C1.2 answer; sigma_px = how many pixels the size is off by)
      across the line of sight: sigma_across = range * angle error (radians)
                                (sigma_angle_deg lumps bearing error and heading error together)
    Then turn that ellipse onto the map. The line of sight points at
    heading + bearing, not at heading alone.
    """
    # TODO 1: sigma_along  (metres)  -- formula in the guide, Part 2, "R from similar triangles"
    sigma_along = obs["range"]**2 * (sigma_px / (f_px * side_m))
    # TODO 2: sigma_across (metres)  -- np.radians() for the angle
    sigma_across = obs["range"] * np.radians(sigma_angle_deg)
    # TODO 3:
    D = np.diag([sigma_along**2, sigma_across**2])
    # TODO 4: Rot = rotation(line-of-sight angle)
    Rot = rotation(heading + np.radians(obs["bearing_deg"]))
    return Rot @ D @ Rot.T


def fuse_markers(kf, observations, marker_map, heading, f_px, side_m):
    """Feed every recognised marker in one camera frame into your KalmanFilter.

    kf:           your KalmanFilter, state [x, y] on the map
    observations: list from measure() (may be empty)
    marker_map:   from load_marker_map()
    Skip any ID that isn't in marker_map (a stray or fake marker must not move the robot).
    Returns the list of marker IDs actually used, in order.
    """
    # TODO: loop; skip unknown IDs; z = landmark_fix(...); R = fix_noise(...);
    #       kf.update(z, H, R) with H = np.eye(2), the same as a GNSS fix
    used_ids = []
    for obs in observations:
        marker_id = obs["id"]
        if marker_id not in marker_map:
            continue
        z = landmark_fix(obs, marker_map[marker_id], heading)
        R = fix_noise(obs, heading, f_px, side_m)
        kf.update(z, np.eye(2), R)
        used_ids.append(marker_id)
    return used_ids
