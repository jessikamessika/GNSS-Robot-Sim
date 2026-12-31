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
# [Unverified] the servo setting is taken as the true angle. calibrate.py measures the real
# angles from the mat's markers and saves them to calib.json; to_car_frame() uses those when
# they exist (camera_mount() below), these constants otherwise.

MAT_FILE = Path(__file__).parent / "mat.json"
CALIB_FILE = Path(__file__).parent / "calib.json"          # calibrate.py writes it (PASS only)
NUDGE_FILE = Path(__file__).parent / "camera_nudge.json"   # calibrate.py --nudge writes it: hidden test offset


def load_mat(path=MAT_FILE):
    """mat.json -> dict. Marker IDs become ints and positions become arrays."""
    cfg = json.loads(Path(path).read_text())
    cfg["markers"] = {int(k): np.array(v, float) for k, v in cfg["markers"].items()}
    return cfg


def load_nudge():
    """The hidden test nudge {pan, tilt, ...} from calibrate.py --nudge, or None. Only aim_camera()
    and calibrate.py's reveal (after saving) read it. The solver never does."""
    try:
        return json.loads(NUDGE_FILE.read_text())
    except (FileNotFoundError, ValueError):
        return None


def aim_camera(px, pan=PAN_SETTING, tilt=TILT_SETTING, nudge=None):
    """The ONE way mat scripts aim the camera: the servo setting plus the hidden nudge, if any.
    nudge=(pan, tilt) overrides the file (calibrate.py --nudge uses it while it tries offsets).
    Prints nothing, so the nudge stays hidden."""
    if nudge is None:
        n = load_nudge() or {}
        nudge = (float(n.get("pan", 0.0)), float(n.get("tilt", 0.0)))
    px.set_cam_pan_angle(pan + nudge[0])
    px.set_cam_tilt_angle(tilt + nudge[1])


def load_calib():
    """calib.json as a dict, or None if there isn't a readable one."""
    try:
        return json.loads(CALIB_FILE.read_text())
    except (FileNotFoundError, ValueError):
        return None


_mount_cache = {"key": None, "value": None}


def camera_mount():
    """(pan_left_deg, tilt_down_deg, source): where the camera really points at the mat pose.

    calib.json if it exists and was measured at today's PAN_SETTING/TILT_SETTING, otherwise the
    servo constants. Read when called (not at import) and again whenever the file changes, so a
    new calibration counts without restarting anything."""
    try:
        st = CALIB_FILE.stat()
        key = (str(CALIB_FILE), st.st_mtime_ns, st.st_size)
    except FileNotFoundError:
        return PAN_LEFT_DEG, TILT_DOWN_DEG, "servo settings (no calib.json)"
    if _mount_cache["key"] != key:
        c = load_calib()
        if c is None:
            value = (PAN_LEFT_DEG, TILT_DOWN_DEG, "servo settings (calib.json unreadable)")
        elif (c.get("pan_setting"), c.get("tilt_setting")) != (PAN_SETTING, TILT_SETTING):
            value = (PAN_LEFT_DEG, TILT_DOWN_DEG,
                     f"servo settings (calib.json was for pan {c.get('pan_setting')}, tilt {c.get('tilt_setting')})")
        else:
            value = (float(c["pan_left_deg"]), float(c["tilt_down_deg"]), f"calib.json from {c.get('time', '?')}")
        _mount_cache.update(key=key, value=value)
    return _mount_cache["value"]


def to_car_frame(obs, pan_left_deg=None, tilt_down_deg=None):
    """One observation from measure() -> the same dict in the car's level frame.
    Angles left as None come from camera_mount() at call time (calib.json or the constants).

    1. Tilt: the camera's forward axis points down by t. Level forward = fwd*cos t - down*sin t.
    2. Pan: turn the (forward, left) pair by the pan angle, like any 2D rotation.
    """
    if pan_left_deg is None or tilt_down_deg is None:
        pan, tilt, _ = camera_mount()
        pan_left_deg = pan if pan_left_deg is None else pan_left_deg
        tilt_down_deg = tilt if tilt_down_deg is None else tilt_down_deg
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
