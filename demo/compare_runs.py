"""Section 8: IMU vs --no-imu, from your run CSVs + what you tape-measured.

Fill demo/runs/section8.csv (one row per run), then on the Mac:
    python3 demo/compare_runs.py

section8.csv columns (cm and degrees, measured on the mat after the car stops):
    run        the CSV name pi_drive.py printed, e.g. run-20261221-101500.csv
    mode       imu or no-imu
    act        normal or covered (markers covered for the last 30 cm, Act 2)
    cam_x_cm   camera lens x: from the mat's LEFT edge (start end), along the drive
    cam_y_cm   camera lens y: from the mat's BOTTOM edge (the edge you drive along, Larkin side)
    rear_y_cm  back-centre of the chassis: from the same BOTTOM edge

True heading = two-point bearing, like a backsight: the camera and the rear point are
both on the car's centreline, CAR_LEN_M apart. Left (toward the markers) = +.
Stdlib only, so it runs on the Mac or the Pi.
"""
import csv
import math
import statistics as st
import sys
from pathlib import Path

CAR_LEN_M = 0.186      # camera lens to rear-centre point, measured once with the tape. Fill it in (e.g. 0.21)
START_X = 0.336       # mat.json start (camera)
RED_X = 1.355         # mat.json red_line_x (front edge of the red box)

RUNS = Path(__file__).parent / "runs"


def last_row(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return rows[-1], rows


def analyse(m):
    end, rows = last_row(RUNS / m["run"])
    tx, ty = float(m["cam_x_cm"]) / 100, float(m["cam_y_cm"]) / 100
    ex, ey = float(end["x"]), float(end["y"])
    out = {
        "run": m["run"], "mode": m["mode"], "act": m.get("act", "normal"),
        "pos_err_cm": 100 * math.hypot(ex - tx, ey - ty),
        "lat_err_cm": 100 * (ey - ty),               # + = estimate thinks it is further left than it is
        "drift_y_cm": 100 * (ty - float(rows[0]["y"])),  # how far the car really wandered sideways
        "gap_cm": 100 * (RED_X - tx),                 # real distance left to the red box (+ = stopped short)
        "buffer_cm": 100 * float(end["buffer_m"]),
        "driven_m": tx - START_X,
    }
    if CAR_LEN_M and m.get("rear_y_cm"):
        true_h = math.degrees(math.asin((ty - float(m["rear_y_cm"]) / 100) / CAR_LEN_M))
        out["head_err_deg"] = float(end["heading_deg"]) - true_h
        out["head_err_per_m"] = abs(out["head_err_deg"]) / max(out["driven_m"], 0.1)
    return out


def main():
    table = RUNS / (sys.argv[1] if len(sys.argv) > 1 else "section8.csv")
    with open(table) as f:
        res = [analyse(m) for m in csv.DictReader(f) if m.get("run", "").strip()]
    cols = ["pos_err_cm", "lat_err_cm", "drift_y_cm", "gap_cm", "buffer_cm", "head_err_deg", "head_err_per_m"]
    print(f"{'run':28s} {'mode':6s} {'act':7s} " + " ".join(f"{c:>14s}" for c in cols))
    for r in res:
        print(f"{r['run']:28s} {r['mode']:6s} {r['act']:7s} "
              + " ".join(f"{r[c]:14.1f}" if c in r else f"{'-':>14s}" for c in cols))
    print()
    groups = {}
    for r in res:
        groups.setdefault((r["mode"], r["act"]), []).append(r)
    for (mode, act), rs in sorted(groups.items()):
        line = f"{mode:6s} {act:7s} n={len(rs)}  "
        for c in ["pos_err_cm", "drift_y_cm", "gap_cm", "head_err_per_m"]:
            vals = [abs(r[c]) for r in rs if c in r]
            if vals:
                sd = f" sd {st.stdev(vals):.1f}" if len(vals) > 1 else ""
                line += f"| {c} {st.mean(vals):.1f}{sd} "
        print(line)
    a = groups.get(("no-imu", "normal"), [])
    b = groups.get(("imu", "normal"), [])
    if a and b:
        def mean(rs, c):
            v = [abs(r[c]) for r in rs if c in r]
            return st.mean(v) if v else None
        print()
        ha, hb = mean(a, "head_err_per_m"), mean(b, "head_err_per_m")
        if ha is not None and hb is not None:
            print(f'Pitch: "Adding a $22 gyro cut my heading drift from {ha:.1f} to {hb:.1f} deg per metre, '
                  f'and the stop-position error from {mean(a, "pos_err_cm"):.1f} to {mean(b, "pos_err_cm"):.1f} cm."')
        else:
            print(f'Pitch: "Adding a $22 gyro cut the stop-position error from {mean(a, "pos_err_cm"):.1f} '
                  f'to {mean(b, "pos_err_cm"):.1f} cm and sideways drift from {mean(a, "drift_y_cm"):.1f} '
                  f'to {mean(b, "drift_y_cm"):.1f} cm."  (set CAR_LEN_M + rear_y_cm for the heading number)')


if __name__ == "__main__":
    main()
