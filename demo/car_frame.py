"""Plumbing for the car: the printed mat's coordinates and the camera's mount angles.

measure() reports markers in the CAMERA's frame. On the car the camera is panned left and
tilted down, so "forward" there points into the floor at an angle. to_car_frame() turns each
observation into the CAR's frame (level, forward = the way the car drives), which is what
landmarks.py and heading.py expect.

Survey analogy: it's like reducing a slope distance to a horizontal distance and adding the
instrument's index correction before you use the angle.
"""
import json
from pathlib import Path

import numpy as np

# Camera mount, as set with px.set_cam_pan_angle / set_cam_tilt_angle.
# On Jess's car: pan NEGATIVE = left, tilt NEGATIVE = down (checked Dec 19). Mat pose = pan -25, tilt -20 (pan -25 so ID 0 fits, Dec 19).
PAN_SETTING = -25
TILT_SETTING = -20
PAN_LEFT_DEG = -PAN_SETTING      # how far the camera looks LEFT of the car's nose (CCW +)
TILT_DOWN_DEG = -TILT_SETTING    # how far it looks DOWN from level (+20)
# [Unverified] the servo setting is taken as the true angle. If fixes come out rotated or
# too long/short, check the real angles with a protractor.

MAT_FILE = Path(__file__).parent / "mat.json"


def load_mat(path=MAT_FILE):
    """mat.json -> dict. Marker IDs become ints and positions become arrays."""
    cfg = json.loads(Path(path).read_text())
    cfg["markers"] = {int(k): np.array(v, float) for k, v in cfg["markers"].items()}
    return cfg


def to_car_frame(obs, pan_left_deg=PAN_LEFT_DEG, tilt_down_deg=TILT_DOWN_DEG):
    """One observation from measure() -> the same dict in the car's level frame.

    1. Tilt: the camera's forward axis points down by t. Level forward = fwd*cos t - down*sin t.
    2. Pan: turn the (forward, left) pair by the pan angle, like any 2D rotation.
    """
    t, p = np.radians(tilt_down_deg), np.radians(pan_left_deg)
    fwd_level = obs["forward"] * np.cos(t) - obs.get("down", 0.0) * np.sin(t)
    left = obs["left"]
    fwd_car = fwd_level * np.cos(p) - left * np.sin(p)
    left_car = fwd_level * np.sin(p) + left * np.cos(p)
    out = dict(obs)
    out.update(forward=float(fwd_car), left=float(left_car),
               range=float(np.hypot(fwd_car, left_car)),
               bearing_deg=float(np.degrees(np.arctan2(left_car, fwd_car))))
    return out


def best_pair(seen):
    """The two observations farthest apart on the map (longest backsight). None if < 2."""
    if len(seen) < 2:
        return None
    pairs = [(a, b) for i, a in enumerate(seen) for b in seen[i + 1:]]
    return max(pairs, key=lambda ab: np.hypot(ab[0]["forward"] - ab[1]["forward"],
                                             ab[0]["left"] - ab[1]["left"]))
