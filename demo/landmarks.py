"""Turn one marker observation into a position fix on the map (a resection).

Map frame:   x along the mat's long edge, y along the short edge, metres, origin = one corner.
Robot frame: forward / left, metres (same as measure() in markers.py).
heading:     radians, the direction the camera faces, measured from the map's +x axis,
             counter-clockwise positive (0 = facing +x, pi/2 = facing +y).
"""
import json
from pathlib import Path

import numpy as np


def load_marker_map(path=Path(__file__).parent / "marker_map.json"):
    """{"0": [x, y], ...} on disk -> {0: np.array([x, y]), ...}."""
    with open(path) as f:
        return {int(k): np.array(v, dtype=float) for k, v in json.load(f).items()}


def rotation(theta):
    """2x2 matrix that turns a vector counter-clockwise by theta radians."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def landmark_fix(obs, marker_xy, heading):
    """Where is the camera on the map?

    obs:       one dict from measure() (uses obs["forward"], obs["left"])
    marker_xy: the marker's surveyed map position, [x, y] (list or array)
    heading:   radians (see top of file)
    Returns np.array([x, y]) of the camera, shape (2,).
    """
    # Camera = marker minus the robot-frame offset rotated into the map frame.
    robot_offset = np.array([obs["forward"], obs["left"]])
    map_offset = rotation(heading) @ robot_offset
    return np.asarray(marker_xy, float) - map_offset



SIGMA_PX_NORMAL = 4.0     # marker size error, px. Dec 30 replay of 6 drives: single fixes scatter like 4 px
SIGMA_PX_FAINT = 5.0      # ...and 5 px for the fainter-edge second look (obs["faint"]). Was 0.5 for both


def fix_noise(obs, heading, f_px, side_m, sigma_px=None, sigma_angle_deg=2.0):
    """R for this fix: a 2x2 covariance in the MAP frame, in m^2.

    Build it in the "line of sight" frame first, where the two errors don't mix:
      along the line of sight:  sigma_along  = range error from the marker's pixel size
                                (sigma_px = how many pixels the measured size is off by)
      across the line of sight: sigma_across = range * angle error (radians)
                                (sigma_angle_deg lumps bearing error and heading error together)
    Then turn that ellipse onto the map. The line of sight points at
    heading + bearing, not at heading alone.
    sigma_px None = SIGMA_PX_FAINT if obs["faint"] (pi_drive's second look), else SIGMA_PX_NORMAL.
    """
    if sigma_px is None:
        sigma_px = SIGMA_PX_FAINT if obs.get("faint") else SIGMA_PX_NORMAL
    sigma_along = obs["range"]**2 * (sigma_px / (f_px * side_m))
    sigma_across = obs["range"] * np.radians(sigma_angle_deg)
    D = np.diag([sigma_along**2, sigma_across**2])
    Rot = rotation(heading + np.radians(obs["bearing_deg"]))
    return Rot @ D @ Rot.T


def fuse_markers(kf, observations, marker_map, heading, f_px, side_m, sigma_angle_deg=2.0):
    """Feed every recognised marker in one camera frame into the KalmanFilter.

    kf:           KalmanFilter, state [x, y] on the map
    observations: list from measure() (may be empty)
    marker_map:   from load_marker_map()
    Skip any ID that isn't in marker_map (a stray or fake marker must not move the robot).
    Returns the list of marker IDs actually used, in order.
    """
    used_ids = []
    for obs in observations:
        marker_id = obs["id"]
        if marker_id not in marker_map:
            continue
        z = landmark_fix(obs, marker_map[marker_id], heading)
        R = fix_noise(obs, heading, f_px, side_m, sigma_angle_deg=sigma_angle_deg)
        kf.update(z, np.eye(2), R)
        used_ids.append(marker_id)
    return used_ids
