"""Camera self-calibration, Stage 1: where does the camera REALLY point? Car parked, motors never on.

car_frame.py used to take the servo settings (pan -25, tilt -20) as the camera's true angles.
This script measures them from the mat's markers and saves a PASS to demo/calib.json, which
to_car_frame() then uses (no calib.json = the servo constants, as before).

Run over SSH on the car, from the repo root (`sudo -v` first: Picarx() can prompt for a password):
  python3 demo/calibrate.py             measure, print PASS/FAIL, save a PASS to demo/calib.json
  python3 demo/calibrate.py --no-save   measure and print only (re-park and compare pan)
  python3 demo/calibrate.py --nudge     test: measure a baseline, then turn the camera by a hidden
                                        4-8 deg. The next calibrate.py run has to find it.
  python3 demo/calibrate.py --end-nudge end the test: camera back, calibration from just before the nudge back
  python3 demo/calibrate.py --reset     delete calib.json and the nudge: back to the servo constants
  python3 demo/calibrate.py --yes       don't wait for Enter (the phone page's Calibrate button uses this)

Started from the phone page (remote.py), it also sends live pictures (live_view.py) and a result card.

How it works:
  1. ~10 still frames, marker corners found to a fraction of a pixel, averaged per marker.
  2. Every corner of every marker goes into ONE camera-pose solve (OpenCV solvePnP), using the
     markers' tape-measured mat.json positions and SIDE_M. A flat target allows two answers
     (a mirror pair): keep the one with the camera above the mat and the lower pixel error.
  3. From that pose: tilt, roll, height, pan (pan is relative to the MAT, so it assumes the car
     is parked straight along it).

Survey analogy: a free-station resection with a total station. You set up over an unknown point,
sight several control points with known coordinates, and a least-squares fit gives you the
instrument's position AND its orientation at once. The pixel residual is the misclosure.

Thresholds marked "tune after 3 real runs" are starting points, not measured yet.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import car_frame
from car_frame import PAN_SETTING, TILT_SETTING, aim_camera, load_mat, to_car_frame
from live_view import LiveView
from markers import DICT, camera_matrix, marker_corners_3d
from pi_see_markers import F_PX, SIDE_M, SIZE, open_camera
from pi_drive import START_POS_M

N_FRAMES = 10            # still frames to average
FRAME_GAP_S = 0.1
SERVO_SETTLE_S = 0.7     # after aiming the camera
MIN_SEEN = 0.5           # a marker counts if it's in at least half the frames
MIN_STEADY_FRAMES = 5    # frames that saw every counted marker, for the repeatability

# PASS rule (tune after 3 real runs)
RMS_PASS_PX = 1.5        # pixel error up to this: PASS
RMS_FAIL_PX = 4.0        # ...up to this: PASS with a WARN. Above: FAIL. Was 2.5: too strict on an uneven mat (Dec 31).
                         # Simulated uneven mats at 2.5-4 px: pan within 0.6 deg, tilt within 2.5 deg, ~0.3 cm of position
REPEAT_MAX_DEG = 0.5     # frame-to-frame spread. Catches a shaky camera or a moving car. NOT accuracy
ROLL_WARN_DEG = 2.0      # roll is reported only (to_car_frame uses pan + tilt): WARN above this
HEIGHT_M = (0.05, 0.30)  # a camera height outside this is impossible on the PiCar-X
F_WARN_FRAC = 0.05       # best-fit focal this far from F_PX: WARN (reported, never changed)

NUDGE_DEG = (4.0, 8.0)   # --nudge size, per nudged axis
NUDGE_TRIES = 10
NUDGE_CHECK_FRAMES = 3

SAME_DEG = 1.0           # angles this close to the last calibration: normal spread between two parkings
MOVED_DEG = 2.0          # further than this: the camera has moved (or the car is parked at another angle)
ORANGE = (0, 140, 255)   # BGR: where the old calibration expected the markers

# Checked in test_calibrate.py (test_marker_position_error_vs_pan): markers 0 + 1 only, random 2 mm errors.
POS_ERR_LINE = "2 mm of marker position error is about 0.6 degrees of pan (simulated)"
PARK_LINE = ("Park the car in the start box with both right wheels (front and rear) on the box's lower edge, so it "
             "points straight along the mat. Pan is measured against the mat, so a crooked car = a wrong pan.")

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


# ---- Pure maths (no hardware: test_calibrate.py runs all of this) --------------------------

def calib_detector():
    """Same marker dictionary as markers.make_detector(), plus sub-pixel corner refinement.
    Only here: the drive scripts keep the plain detector (faster per frame)."""
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(DICT, p)


def detect(gray, det):
    """One image -> {marker id: 4x2 corners} (OpenCV order: top-left, top-right, bottom-right, bottom-left)."""
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(np.float64) for c, i in zip(corners, ids.ravel())}


def steady_corners(frames, known):
    """frames: [{id: corners}] -> (averaged corners {id: 4x2}, steady frames [{id: corners}]).
    A marker counts if it's in at least MIN_SEEN of the frames. Steady frames saw every counted marker."""
    ids = [i for i in sorted(known) if sum(i in f for f in frames) >= MIN_SEEN * max(len(frames), 1)]
    avg = {i: np.mean([f[i] for f in frames if i in f], axis=0) for i in ids}
    steady = [{i: f[i] for i in ids} for f in frames if all(i in f for i in ids)]
    return avg, steady


def stack_points(corners_by_id, mm, side_m):
    """Mat (x, y, 0) of every corner, and the matching pixel. The printed markers' top edge faces the
    mat's +y (checked on sf-demo-mat-v3.pdf), so marker_corners_3d() shifted to the marker's centre
    lands each corner on its mat position."""
    ids = sorted(corners_by_id)
    obj = np.vstack([marker_corners_3d(side_m).astype(np.float64) + [mm[i][0], mm[i][1], 0.0] for i in ids])
    img = np.vstack([np.asarray(corners_by_id[i], np.float64).reshape(4, 2) for i in ids])
    return obj, img


def rms_px(obj, img, rvec, tvec, K):
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    return float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))


def pose_from(rvec, tvec, h0_deg=0.0):
    """OpenCV pose (mat -> camera) -> the camera's angles and position on the mat.

    The columns of R^T are the camera's own axes written in mat coordinates:
      x = image right, y = image down, z = straight out of the lens.
    """
    R, _ = cv2.Rodrigues(rvec)
    W = R.T
    right, down, fwd = W[:, 0], W[:, 1], W[:, 2]
    c = -W @ np.asarray(tvec, float).reshape(3)
    pan = np.degrees(np.arctan2(fwd[1], fwd[0])) - h0_deg
    return {
        "pan_left_deg": float((pan + 180) % 360 - 180),                         # CCW from the mat's +x, + = left
        "tilt_down_deg": float(np.degrees(np.arcsin(np.clip(-fwd[2], -1, 1)))),  # lens axis below level
        "roll_deg": float(np.degrees(np.arctan2(-right[2], -down[2]))),          # + = right side of the image down
        "height_m": float(c[2]),
        "x_m": float(c[0]),
        "y_m": float(c[1]),
    }


def solve_pose(corners_by_id, mm, f_px, side_m, size=SIZE, h0_deg=0.0):
    """ONE camera pose from every corner together -> dict (angles, position, rms_px) or None.

    A flat target gives two answers (IPPE returns both). Keep the one with the camera above the mat,
    then the lower pixel error, polished with Levenberg-Marquardt."""
    obj, img = stack_points(corners_by_id, mm, side_m)
    K = camera_matrix(f_px, size[0], size[1])
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
    best = None
    for r, t in zip(rvecs, tvecs):
        r, t = cv2.solvePnPRefineLM(obj, img, K, None, r.copy(), t.copy())
        if pose_from(r, t)["height_m"] <= 0:
            continue                      # the mirror answer: camera under the mat
        e = rms_px(obj, img, r, t, K)
        if best is None or e < best[0]:
            best = (e, r, t)
    if best is None:
        return None
    return dict(pose_from(best[1], best[2], h0_deg), rms_px=best[0])


def best_focal(corners_by_id, mm, f_px, side_m, size=SIZE, lo=0.7, hi=1.4, iters=40):
    """The focal length (px) that makes the corners fit the mat's known marker spacing best.
    Golden-section search on the pixel error. Reported only: F_PX is never changed here."""
    def err(f):
        p = solve_pose(corners_by_id, mm, f, side_m, size)
        return np.inf if p is None else p["rms_px"]
    g = (np.sqrt(5) - 1) / 2
    a, b = lo * f_px, hi * f_px
    c, d = b - g * (b - a), a + g * (b - a)
    ec, ed = err(c), err(d)
    for _ in range(iters):
        if ec < ed:
            b, d, ed = d, c, ec
            c = b - g * (b - a)
            ec = err(c)
        else:
            a, c, ec = c, d, ed
            d = a + g * (b - a)
            ed = err(d)
    return float((a + b) / 2)


def check_bar(corners_by_id, mm, f_px, side_m, size=SIZE):
    """Each marker alone (as the drive does), then the 3D distance between each pair vs the map.
    {(a, b): (measured m, map m)}."""
    K = camera_matrix(f_px, size[0], size[1])
    pos = {}
    for i, c in corners_by_id.items():
        ok, _, t = cv2.solvePnP(marker_corners_3d(side_m), np.asarray(c, np.float32), K, None,
                                flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            pos[i] = t.ravel()
    ids = sorted(pos)
    return {(a, b): (float(np.linalg.norm(pos[a] - pos[b])), float(np.linalg.norm(mm[a] - mm[b])))
            for k, a in enumerate(ids) for b in ids[k + 1:]}


def calibrate(frames, mat, f_px=F_PX, side_m=SIDE_M, size=SIZE):
    """Frames of {id: corners} -> result dict: verdict (PASS / FAIL / REFUSED), pose, checks, report lines.
    Never touches the nudge file (test_calibrate.py checks that)."""
    mm, h0 = mat["markers"], float(mat.get("start_heading_deg", 0.0))
    avg, steady = steady_corners(frames, mm)
    ids = sorted(avg)
    res = {"ids": ids, "n_frames": len(frames), "n_steady": len(steady), "f_px": f_px, "checks": []}
    if len(ids) < 2:
        res.update(verdict="REFUSED", lines=[
            f"REFUSED: sees known markers {ids or 'none'} in most of the {len(frames)} frames, needs 2 or more.",
            "  -> Car in the start box? Camera at the mat pose? Mat flat, no glare? "
            "(python3 demo/pi_see_markers.py --pose --save shows what the camera sees.)"])
        return res

    checks = res["checks"]
    pose = solve_pose(avg, mm, f_px, side_m, size, h0)
    if pose is None:
        checks.append((FAIL, "no answer with the camera above the mat",
                       "Marker corners don't match mat.json at all: wrong mat, or markers swapped/rotated?"))
        res.update(verdict=FAIL, pose=None)
        res["lines"] = report_lines(res)
        return res
    res["pose"] = pose

    rms = pose["rms_px"]
    if rms <= RMS_PASS_PX:
        checks.append((PASS, f"pixel error {rms:.2f} px RMS (PASS up to {RMS_PASS_PX})", ""))
    elif rms <= RMS_FAIL_PX:
        checks.append((WARN, f"pixel error {rms:.2f} px RMS (PASS up to {RMS_PASS_PX}, FAIL above {RMS_FAIL_PX})",
                       "Usable, but check: mat flat? markers where mat.json says? focal line below?"))
    else:
        checks.append((FAIL, f"pixel error {rms:.2f} px RMS (FAIL above {RMS_FAIL_PX})",
                       "The corners don't fit the mat: flatten the mat, check no marker has moved from its "
                       "mat.json position, check SIDE_M and the focal line below, no glare. Then run again."))

    per = [p for p in (solve_pose(f, mm, f_px, side_m, size, h0) for f in steady) if p is not None]
    if len(per) < MIN_STEADY_FRAMES:
        res["repeat"] = None
        checks.append((FAIL, f"only {len(per)} of {len(frames)} frames saw all of markers {ids}",
                       "A marker flickers in and out: glare or a marker at the edge of the picture. "
                       "Fix the light or the parking, run again."))
    else:
        rep = {k: float(np.std([p[k] for p in per], ddof=1)) for k in
               ("pan_left_deg", "tilt_down_deg", "roll_deg", "height_m")}
        res["repeat"] = rep
        worst = max(rep["pan_left_deg"], rep["tilt_down_deg"], rep["roll_deg"])
        if worst <= REPEAT_MAX_DEG:
            checks.append((PASS, f"repeatability {worst:.2f} deg (frame to frame, limit {REPEAT_MAX_DEG})", ""))
        else:
            checks.append((FAIL, f"repeatability {worst:.2f} deg frame to frame (limit {REPEAT_MAX_DEG})",
                           "The camera or the car moved while measuring: don't touch the car, check the "
                           "camera mount screws are tight, run again."))

    h = pose["height_m"]
    if HEIGHT_M[0] <= h <= HEIGHT_M[1]:
        checks.append((PASS, f"camera height {h * 100:.1f} cm", ""))
    else:
        checks.append((FAIL, f"camera height {h * 100:.1f} cm is impossible "
                             f"(expected {HEIGHT_M[0] * 100:.0f}-{HEIGHT_M[1] * 100:.0f} cm)",
                       "Scale is off: check SIDE_M (70 mm black square) and the focal line below."))

    off = float(np.hypot(pose["x_m"] - mat["start"][0], pose["y_m"] - mat["start"][1]))
    if off <= START_POS_M:
        checks.append((PASS, f"camera {off * 100:.1f} cm from the start box", ""))
    else:
        checks.append((FAIL, f"camera {off * 100:.1f} cm from the start box (limit {START_POS_M * 100:.0f} cm)",
                       "Park the car in the start box, then run again."))

    if abs(pose["roll_deg"]) > ROLL_WARN_DEG:
        checks.append((WARN, f"roll {pose['roll_deg']:+.1f} deg (reported only: the drive ignores roll)",
                       f"Above {ROLL_WARN_DEG:.0f} deg: is the camera bracket bent or the mat not flat?"))

    f_best = best_focal(avg, mm, f_px, side_m, size)
    res["f_best"] = f_best
    if abs(f_best / f_px - 1) > F_WARN_FRAC:
        checks.append((WARN, f"best-fit focal {f_best:.0f} px vs F_PX {f_px:.0f} ({(f_best / f_px - 1) * 100:+.0f}%)",
                       "Reported only, F_PX not changed. Re-measure it: "
                       "python3 demo/pi_see_markers.py --calibrate <distance m>"))
    res["spacing"] = check_bar(avg, mm, f_px, side_m, size)

    res["verdict"] = FAIL if any(s == FAIL for s, _, _ in checks) else PASS
    res["lines"] = report_lines(res)
    return res


def report_lines(res):
    """The printed report for a PASS or FAIL result."""
    p, rep = res.get("pose"), res.get("repeat")
    out = [f"markers used: {res['ids']}  ({res['n_frames']} frames, {res['n_steady']} saw all of them)"]
    if p:
        def rp(k, scale=1.0, unit="deg"):
            return f"repeatability ±{rep[k] * scale:.2f} {unit}" if rep else "repeatability: not enough frames"
        out += [
            f"camera, solved from all {4 * len(res['ids'])} corners at once:",
            f"  pan    {p['pan_left_deg']:5.1f} deg left of the mat's long edge   {rp('pan_left_deg')}",
            "         (pan is measured against the MAT: it assumes the car is parked straight along it)",
            f"  tilt   {p['tilt_down_deg']:5.1f} deg down                         {rp('tilt_down_deg')}",
            f"  roll   {p['roll_deg']:+5.1f} deg (+ = image's right side down) {rp('roll_deg')}",
            f"  height {p['height_m'] * 100:5.1f} cm above the mat                {rp('height_m', 1000, 'mm')}",
            f"  camera at x {p['x_m']:.3f} y {p['y_m']:.3f} m on the mat",
            f"  servo settings pan {PAN_SETTING:+.0f}, tilt {TILT_SETTING:+.0f}: the old constants assumed "
            f"{-PAN_SETTING:.0f} left, {-TILT_SETTING:.0f} down",
            "  repeatability = frame-to-frame spread with the car still. It is NOT accuracy:",
            f"  {POS_ERR_LINE}.",
        ]
    if "f_best" in res:
        out.append(f"focal: F_PX {res['f_px']:.0f} in use; best fit to the marker spacing {res['f_best']:.0f} px "
                   f"({(res['f_best'] / res['f_px'] - 1) * 100:+.1f}%). Reported only, not changed.")
    if res.get("spacing"):
        out.append("check bar (each marker alone): " + "   ".join(
            f"{a}-{b}: {m:.3f} m (map {w:.3f})" for (a, b), (m, w) in res["spacing"].items()))
    for status, msg, fix in res["checks"]:
        out.append(f"{status:4s}  {msg}")
        if fix and status != PASS:
            out.append(f"      -> {fix}")
    rms = f"pixel error {p['rms_px']:.2f} px RMS" if p else "no pose"
    out.append(f"RESULT: {res['verdict']} ({rms})")
    if res["verdict"] == FAIL:
        out.append("Not saved: fix the FAIL line(s) above and run again.")
    return out


def calib_record(res, now=None):
    """The calib.json contents for a PASS result. Refuses anything else."""
    if res.get("verdict") != PASS:
        raise ValueError("only a PASS is ever saved")
    p = res["pose"]
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
        "pan_setting": PAN_SETTING, "tilt_setting": TILT_SETTING,
        "pan_left_deg": round(p["pan_left_deg"], 3), "tilt_down_deg": round(p["tilt_down_deg"], 3),
        "roll_deg": round(p["roll_deg"], 3), "height_m": round(p["height_m"], 4),
        "x_m": round(p["x_m"], 4), "y_m": round(p["y_m"], 4), "rms_px": round(p["rms_px"], 3),
        "repeatability": {k: round(v, 4) for k, v in (res.get("repeat") or {}).items()},
        "markers": res["ids"], "f_px_used": res["f_px"], "f_px_best_fit": round(res.get("f_best", 0.0), 1),
        "_note": "calibrate.py: camera mount at the mat pose. Pan assumes the car was parked straight along the mat.",
    }


def write_json(path, data):
    """Write the whole file or nothing (camera_mount() may read it at any moment)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def turn_words(deg, pos, neg):
    return f"{abs(deg):.1f} deg {pos if deg >= 0 else neg}"


def nudge_rows(pose, nudge):
    """[(name, commanded, found, word for +, word for -)] for pan and tilt, in degrees from the baseline.
    Servo pan/tilt NEGATIVE = left/down (Jess's car), so the signs flip."""
    base = nudge["baseline"]
    return [("pan ", -float(nudge.get("pan", 0.0)), pose["pan_left_deg"] - base["pan_left_deg"], "left", "right"),
            ("tilt", -float(nudge.get("tilt", 0.0)), pose["tilt_down_deg"] - base["tilt_down_deg"], "down", "up")]


def reveal_lines(pose, nudge):
    """After saving only: the commanded hidden nudge next to the change this calibration found,
    both measured from the --nudge baseline."""
    out = ["hidden nudge vs what I found (commanded nudge: the servo may not land exactly where it was told)"]
    for name, cmd, found, pos, neg in nudge_rows(pose, nudge):
        c = "not nudged" if cmd == 0 else turn_words(cmd, pos, neg)
        out.append(f"  {name}: commanded {c:15s} found {turn_words(found, pos, neg):15s} "
                   f"(difference {found - cmd:+.1f} deg)")
    out.append("  python3 demo/calibrate.py --end-nudge ends the test (phone page: End bump test).")
    return out


# ---- For the phone page: the result card and the picture ------------------------------------

def expected_corners(pose, pan_left_deg, tilt_down_deg, mat, f_px=F_PX, side_m=SIDE_M, size=SIZE):
    """{id: 4x2 pixels} where the mat's markers would appear if the camera pointed at these angles instead,
    from the same spot. Markers that would be behind the camera are left out. Inverse of pose_from()."""
    R, t = camera_rt(pose, pan_left_deg, tilt_down_deg, float(mat.get("start_heading_deg", 0.0)))
    K, out = camera_matrix(f_px, size[0], size[1]), {}
    for i in mat["markers"]:
        obj, _ = stack_points({i: np.zeros((4, 2))}, mat["markers"], side_m)
        cam = obj @ R.T + t
        if cam[:, 2].min() > 0.02:
            px = cam @ K.T
            out[i] = px[:, :2] / px[:, 2:]
    return out


def camera_rt(pose, pan_left_deg, tilt_down_deg, h0_deg=0.0):
    """Rotation and translation (mat -> camera) for the pose's position and roll, at the given pan and tilt."""
    psi, t, r = np.radians(h0_deg + pan_left_deg), np.radians(tilt_down_deg), np.radians(pose["roll_deg"])
    fwd = np.array([np.cos(t) * np.cos(psi), np.cos(t) * np.sin(psi), -np.sin(t)])
    right0 = np.array([np.sin(psi), -np.cos(psi), 0.0])
    down0 = np.cross(fwd, right0)
    R = np.array([np.cos(r) * right0 + np.sin(r) * down0, -np.sin(r) * right0 + np.cos(r) * down0, fwd])
    return R, -R @ np.array([pose["x_m"], pose["y_m"], pose["height_m"]])


def misplaced_m(pose, old_pan, old_tilt, ids, mat):
    """How far off the drive would place these markers if it still used the old angles (mean, metres on the
    floor). The same to_car_frame() the drive uses, once with the old angles and once with the new ones."""
    R, t = camera_rt(pose, pose["pan_left_deg"], pose["tilt_down_deg"], float(mat.get("start_heading_deg", 0.0)))
    d = []
    for i in ids:
        x, y, z = R @ np.array([*mat["markers"][i], 0.0]) + t
        obs = {"id": i, "forward": z, "left": -x, "down": y}
        a, b = to_car_frame(obs, old_pan, old_tilt), to_car_frame(obs, pose["pan_left_deg"], pose["tilt_down_deg"])
        d.append(np.hypot(a["forward"] - b["forward"], a["left"] - b["left"]))
    return float(np.mean(d))


def ago(saved, now=None):
    """A calib.json "time" -> '12 min ago'."""
    try:
        s = (time.time() if now is None else now) - time.mktime(time.strptime(saved, "%Y-%m-%d %H:%M:%S"))
    except (TypeError, ValueError):
        return "at an unknown time"
    if s < 90:
        return "just now"
    return f"{s / 60:.0f} min ago" if s < 5400 else f"{s / 3600:.0f} h ago" if s < 172800 else f"{s / 86400:.0f} days ago"


def both_turns(pan, tilt):
    """Pan and tilt change in words, leaving out an axis that didn't turn. + pan = left, + tilt = down."""
    turned = [turn_words(d, *w).replace(" deg", "°") for d, w in ((pan, ("left", "right")), (tilt, ("down", "up")))
              if abs(d) >= 0.05]
    return ", ".join(turned) or "none"


def make_card(res, old, mat, saved=False, nudge=None, now=None):
    """The phone page's result card: {status: pass/warn/fail, title, rows: [[label, value]], notes: [...]}.
    old: {"pan", "tilt", "time"} = what the drives used until now (time None = servo settings, never calibrated).
    saved: False for --no-save. nudge: the bump test's file contents, only once the answer is saved."""
    was = f"the calibration from {ago(old['time'], now)}" if old["time"] else "the servo settings (never calibrated)"
    if res["verdict"] == "REFUSED":
        n = len(res["ids"])
        return {"status": "fail", "title": f"FAIL: sees {n} marker{'' if n == 1 else 's'}, needs 2 or more", "rows": [],
                "notes": ["Is the car in the start box? Is the mat flat, with no glare and nobody's hand in the way? "
                          "Then tap Calibrate again.", f"Nothing saved. Drives still use {was}."]}
    if res["verdict"] == FAIL:
        bad = [(m, fix) for s, m, fix in res["checks"] if s == FAIL]
        return {"status": "fail", "title": "FAIL: nothing saved", "rows": [["Problem", m] for m, _ in bad],
                "notes": [bad[0][1], f"Drives still use {was}."]}

    p = res["pose"]
    dpan, dtilt = p["pan_left_deg"] - old["pan"], p["tilt_down_deg"] - old["tilt"]
    worst = max(abs(dpan), abs(dtilt))
    rows = [["Camera points", f"{p['pan_left_deg']:.1f}° left, {p['tilt_down_deg']:.1f}° down"],
            ["Pixel error", f"{p['rms_px']:.1f} px (fails above {RMS_FAIL_PX:.0f})"]]
    notes = [f"Warning: {m}" for s, m, _ in res["checks"] if s == WARN]
    if nudge:
        (_, c1, f1, _, _), (_, c2, f2, _, _) = nudge_rows(p, nudge)
        rows += [["Hidden bump", f"{both_turns(c1, c2)} (what the servo was told)"],
                 ["Calibration found", both_turns(f1, f2)]]
    elif old["time"]:
        rows.append(["Change", f"{both_turns(dpan, dtilt)} since the last one ({ago(old['time'], now)})"])
        if worst > MOVED_DEG:
            notes.append("The camera has moved (check its tape), or the car is parked at a different angle.")
    rows.append(["Old calibration" if old["time"] else "Servo settings",
                 f"would place the markers {misplaced_m(p, old['pan'], old['tilt'], res['ids'], mat) * 100:.1f} cm off"])
    notes.append("Picture: green = the markers, orange = where the old numbers expected them.")
    if saved:
        status, title = "pass", "PASS: calibration saved"
    elif not old["time"]:
        status, title = "warn", "CHECK: works, but nothing is saved yet. Tap Calibrate"
    elif worst <= SAME_DEG:
        status, title = "pass", "CHECK: saved calibration still fits"
    elif worst <= MOVED_DEG:
        status, title = "warn", "CHECK: small change. Park again and repeat"
    else:
        status, title = "warn", "CHECK: camera moved. Tap Calibrate"
    return {"status": status, "title": title, "rows": rows, "notes": notes}


def show_card(card):
    """Hand the card to the phone page (remote.py picks this line out of the output). Nothing over SSH."""
    if os.environ.get("PICAR_REMOTE"):
        print("@card " + json.dumps(card), flush=True)


class PhoneView:
    """The live pictures. All of it does nothing when the script was started over SSH (LiveView is off)."""

    def __init__(self, mat):
        self.mm, self.view, self.last = mat["markers"], LiveView(mat=mat), None

    def _offer(self, frame, corners, phase):
        self.view.offer(frame, [{"id": i, "corners": c} for i, c in corners.items() if i in self.mm], phase=phase)

    def show(self, frame, corners, phase):
        self.last = (frame, corners)
        self._offer(frame, corners, phase)

    def close(self, phase, old_corners=None):
        """The last picture stays on the page, with the old expectation in orange under the green outlines."""
        if self.view.on and self.last is not None:
            frame, corners = self.last[0].copy(), self.last[1]
            for c in (old_corners or {}).values():
                cv2.polylines(frame, [np.clip(c, -5000, 5000).round().astype(int)], True, ORANGE, 7)
            self._offer(frame, corners, phase)
        self.view.close(phase=phase)


def pick_nudge(rng):
    """Random hidden nudge in servo degrees: pan, tilt or both, each 4-8 deg either way."""
    axes = rng.choice(["pan", "tilt", "both"])
    def one():
        return round(float(rng.choice([-1.0, 1.0]) * rng.uniform(*NUDGE_DEG)), 1)
    return (one() if axes in ("pan", "both") else 0.0,
            one() if axes in ("tilt", "both") else 0.0)


def choose_nudge(markers_in_view, rng, tries=NUDGE_TRIES):
    """Try random nudges until one still shows 2+ known markers. markers_in_view(dp, dt) -> count.
    (At pan -15 marker 0 is cut off, so some nudges lose it.) None if every try failed."""
    for k in range(tries):
        dp, dt = pick_nudge(rng)
        n = markers_in_view(dp, dt)
        print(f"  nudge try {k + 1}: {'OK' if n >= 2 else 'fewer than 2 markers in view, trying again'}")
        if n >= 2:
            return dp, dt
    return None


def do_nudge(px, baseline, mm, look, rng=None, path=None):
    """--nudge after its own fresh baseline measurement. Returns True if a nudge was saved.
    look(n) -> n frames of {id: corners} from the camera as it points now."""
    path = car_frame.NUDGE_FILE if path is None else path
    if baseline["verdict"] != PASS:
        print(f"Baseline {baseline['verdict']}: NOT nudging. Fix the line(s) above first.")
        return False
    rng = np.random.default_rng() if rng is None else rng

    def in_view(dp, dt):
        aim_camera(px, nudge=(dp, dt))
        time.sleep(SERVO_SETTLE_S)
        return min(sum(i in mm for i in f) for f in look(NUDGE_CHECK_FRAMES))

    pick = choose_nudge(in_view, rng)
    if pick is None:
        aim_camera(px, nudge=(0.0, 0.0))
        print(f"No nudge kept 2 markers in view after {NUDGE_TRIES} tries. Camera back at the mat pose, nothing saved.")
        return False
    p = baseline["pose"]
    write_json(path, {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pan": pick[0], "tilt": pick[1],
        "baseline": {k: p[k] for k in ("pan_left_deg", "tilt_down_deg", "roll_deg", "height_m", "x_m", "y_m")},
        "before": calib_record(baseline),          # --end-nudge puts this back
        "_note": "calibrate.py --nudge: hidden test offset added by car_frame.aim_camera(). Don't look: --end-nudge ends it.",
    })
    print(f"Camera nudged by a hidden amount (in {path.name}: don't open it).")
    print("DON'T MOVE THE CAR between now and the next calibration: the reveal compares against the baseline "
          "just measured from exactly here.")
    print("Next: python3 demo/calibrate.py")
    return True


def finish(res, no_save, calib_path=None, nudge_path=None, now=None):
    """After a plain measurement: save a PASS (unless --no-save), and only then reveal any nudge."""
    calib_path = car_frame.CALIB_FILE if calib_path is None else Path(calib_path)
    nudge_path = car_frame.NUDGE_FILE if nudge_path is None else Path(nudge_path)
    if res["verdict"] != PASS:
        return False
    if no_save:
        print("--no-save: nothing saved. Re-park against the edge and run again to compare pan.")
        return False
    write_json(calib_path, calib_record(res, now))
    print(f"saved {calib_path.name}: the mat scripts use it from now on (--reset to go back to the servo settings)")
    if nudge_path.exists():                       # read only now, after the answer is saved
        nudge = json.loads(nudge_path.read_text())
        print("\n".join(reveal_lines(res["pose"], nudge)))
    return True


def end_nudge(calib_path=None, nudge_path=None):
    """End the bump test: the camera goes back (next time a script aims it), and so does the calibration
    measured just before the bump. Returns False if there was no test."""
    calib_path = Path(calib_path or car_frame.CALIB_FILE)
    nudge = car_frame.load_nudge()
    nudge_path = Path(nudge_path or car_frame.NUDGE_FILE)
    if not nudge_path.exists():
        print("no bump test running: nothing changed")
        return False
    if nudge and nudge.get("before"):
        write_json(calib_path, nudge["before"])      # first, so a crash in between can't leave the bumped numbers
        print(f"calibration from {nudge['before']['time']} is back (measured just before the bump)")
    else:                                            # a nudge file from before --end-nudge existed
        calib_path.unlink(missing_ok=True)
        print("no calibration from before the bump: calibrate again before driving")
    nudge_path.unlink()
    print("bump test ended: the next script points the camera back at the mat pose")
    return True


def reset(calib_path=None, nudge_path=None):
    gone = []
    for p in (calib_path or car_frame.CALIB_FILE, nudge_path or car_frame.NUDGE_FILE):
        if Path(p).exists():
            Path(p).unlink()
            gone.append(Path(p).name)
    print(f"deleted {', '.join(gone)}" if gone else "nothing to delete")
    print(f"mat scripts now use the servo settings (pan {PAN_SETTING}, tilt {TILT_SETTING}) and no nudge.")


# ---- On the car ----------------------------------------------------------------------------

def look_frames(cam, n=N_FRAMES, det=None, show=None, phase="measuring"):
    """n frames of {id: corners}. show(frame, corners, phase): the phone's live view."""
    det = det or calib_detector()
    frames = []
    for k in range(n):
        frame = cam.capture_array()                                    # RGB888 = BGR byte order
        frames.append(detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), det))
        if show:
            show(frame, frames[-1], f"{phase} {k + 1}/{n}")
        time.sleep(FRAME_GAP_S)
    return frames


def measure_on_car(args):
    from picarx import Picarx                         # over SSH: needs `sudo -v` first
    px = Picarx()
    px.stop()                                         # motors off, and they stay off
    mat = load_mat()
    pan, tilt, source = car_frame.camera_mount()      # what the drives use until now
    saved = car_frame.load_calib() if source.startswith("calib.json") else None
    old = {"pan": pan, "tilt": tilt, "time": saved and saved.get("time")}
    phone, cam, done, orange = PhoneView(mat), None, "stopped", None
    try:
        aim_camera(px)
        time.sleep(SERVO_SETTLE_S)
        cam = open_camera()                           # automatic exposure: the car is still
        res = calibrate(look_frames(cam, show=phone.show), mat)
        print("\n".join(res["lines"]))
        if res.get("pose"):
            orange = expected_corners(res["pose"], pan, tilt, mat)
        if args.nudge:
            ok = do_nudge(px, res, mat["markers"],
                          lambda n: look_frames(cam, n, show=phone.show, phase="bumping the camera"))
            if ok:                                    # orange = where the markers were before the bump
                orange = expected_corners(res["pose"], res["pose"]["pan_left_deg"], res["pose"]["tilt_down_deg"], mat)
                card = {"status": "warn", "title": "Camera bumped by a hidden amount", "rows": [],
                        "notes": ["Don't move the car. Tap Calibrate camera to find out how far it turned.",
                                  "Picture: orange = where the markers were before the bump."]}
            elif res["verdict"] == PASS:
                card = {"status": "fail", "title": "No bump: markers would leave the picture", "rows": [],
                        "notes": ["The camera is back where it was. Tap Bump the camera again."]}
            else:
                card = make_card(res, old, mat)
                card["notes"].insert(0, "The camera was not bumped. Calibration has to pass first.")
        else:
            finish_ok = finish(res, args.no_save)
            ok = finish_ok or (args.no_save and res["verdict"] == PASS)
            card = make_card(res, old, mat, saved=finish_ok, nudge=car_frame.load_nudge() if finish_ok else None)
        done = card["title"]
        show_card(card)
    finally:
        if cam:
            cam.stop()
        px.stop()
        phone.close(done, orange)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description="Measure where the camera really points (car parked, motors off).")
    ap.add_argument("--no-save", action="store_true", help="measure and print only, save nothing")
    ap.add_argument("--nudge", action="store_true", help="test: baseline, then a hidden 4-8 deg camera nudge")
    ap.add_argument("--end-nudge", action="store_true", help="end the test: back to the calibration before the nudge")
    ap.add_argument("--reset", action="store_true", help="delete calib.json and the nudge")
    ap.add_argument("--yes", action="store_true", help="the car is parked: don't wait for Enter")
    args = ap.parse_args()

    if args.reset:
        reset()
        return 0
    if args.end_nudge:
        before = (car_frame.load_nudge() or {}).get("before")
        if not end_nudge():
            card = {"status": "warn", "title": "No bump test is running", "rows": [], "notes": []}
        elif before:
            card = {"status": "pass", "title": "Bump test ended", "rows": [],
                    "notes": ["The camera goes back when the next script starts, and the calibration from just "
                              "before the bump is back too."]}
        else:
            card = {"status": "warn", "title": "Bump test ended: calibrate now", "rows": [],
                    "notes": ["There was no calibration from before the bump."]}
        show_card(card)
        return 0
    if args.nudge and car_frame.NUDGE_FILE.exists():
        print("Already nudged. Calibrate to find it (python3 demo/calibrate.py), or --end-nudge first.")
        show_card({"status": "warn", "title": "The camera is already bumped", "rows": [],
                   "notes": ["Tap Calibrate camera to find out how far it turned."]})
        return 1

    print(PARK_LINE)
    if not args.yes:
        try:
            input("Press Enter when parked (the motors stay off)... ")
        except EOFError:
            print()
    try:
        return measure_on_car(args)
    except KeyboardInterrupt:
        print("\nstopped before the end")
        return 130


if __name__ == "__main__":
    sys.exit(main())
