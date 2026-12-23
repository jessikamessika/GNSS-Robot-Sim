"""Section 8: IMU vs --no-imu, from your run CSVs + what you tape-measured.

Fill demo/runs/section8.csv (one row per run), then on the Mac:
    python3 demo/compare_runs.py

section8.csv columns (cm and degrees, measured on the mat after the car stops):
    run        the CSV name pi_drive.py printed, e.g. run-20261221-101500.csv
    mode       imu or no-imu
    act        normal, covered (stop mode, markers 1+2 covered after the start check = "tunnel"),
               or covered-turn (same, default turn mode)
    cam_x_cm   camera lens x: from the mat's LEFT edge (start end), along the drive
    cam_y_cm   camera lens y: from the mat's BOTTOM edge (the edge you drive along, Larkin side)
    rear_y_cm  rear tape mark (same sideways offset as the lens): from the same BOTTOM edge

What it reports, in Point One terms (Dec 23 2026):
    blind_m        metres the car drove since its last marker fix (its "GNSS outage")
    err_pct_blind  stop-position error as % of the blind distance (how fast dead reckoning drifts)
    err_vs_buf     true error / the car's own safety buffer (3 sigma). Under 1 = the car knew how
                   wrong it could be. Over 1 = "misleading": it was more wrong than it thought,
                   like a position error beyond its protection level.
    outcome        turned or stopped (did it commit to the Larkin turn?)

True heading = two-point bearing, like a backsight: the camera and the rear mark are
on a line parallel to the car's centreline, CAR_LEN_M apart. Left (toward the markers) = +.
Stdlib only, so it runs on the Mac or the Pi.
"""
import csv
import math
import statistics as st
import sys
from pathlib import Path

CAR_LEN_M = 0.186     # camera lens to rear tape mark, measured once (Jess, Dec 21)
START_X = 0.336       # mat.json start (camera)
RED_X = 1.355         # mat.json red_line_x (front edge of the red box)

RUNS = Path(__file__).parent / "runs"


def load_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def blind_distance(rows):
    """Estimated path length (m) after the last row that used a marker fix."""
    last = max((i for i, r in enumerate(rows) if r.get("used", "").strip()), default=None)
    start = 0 if last is None else last
    d = 0.0
    for a, b in zip(rows[start:], rows[start + 1:]):
        d += math.hypot(float(b["x"]) - float(a["x"]), float(b["y"]) - float(a["y"]))
    return d, last is not None


def analyse(m):
    rows = load_rows(RUNS / m["run"])
    end = rows[-1]
    tx, ty = float(m["cam_x_cm"]) / 100, float(m["cam_y_cm"]) / 100
    ex, ey = float(end["x"]), float(end["y"])
    blind, had_fix = blind_distance(rows)
    out = {
        "run": m["run"], "mode": m["mode"], "act": m.get("act", "normal") or "normal",
        "pos_err_cm": 100 * math.hypot(ex - tx, ey - ty),
        "lat_err_cm": 100 * (ey - ty),               # + = estimate thinks it is further left than it is
        "drift_y_cm": 100 * (ty - float(rows[0]["y"])),  # how far the car really wandered sideways
        "gap_cm": 100 * (RED_X - tx),                 # real distance left to the red box (+ = stopped short)
        "buffer_cm": 100 * float(end["buffer_m"]),
        "blind_m": blind,
        "driven_m": tx - START_X,
        "outcome": "turned" if any(r["phase"] == "turning" for r in rows) else "stopped",
        "had_fix": had_fix,
    }
    if blind > 0.05:
        out["err_pct_blind"] = out["pos_err_cm"] / blind     # cm per m = %
    if out["buffer_cm"] > 0:
        out["err_vs_buf"] = out["pos_err_cm"] / out["buffer_cm"]
    if CAR_LEN_M and m.get("rear_y_cm", "").strip():
        s = (ty - float(m["rear_y_cm"]) / 100) / CAR_LEN_M
        true_h = math.degrees(math.asin(max(-1.0, min(1.0, s))))
        out["head_err_deg"] = float(end["heading_deg"]) - true_h
        out["head_err_per_m"] = abs(out["head_err_deg"]) / max(out["driven_m"], 0.1)
    return out


def mean_abs(rs, c):
    v = [abs(r[c]) for r in rs if c in r]
    return st.mean(v) if v else None


def summary_line(mode, act, rs):
    line = f"{mode:6s} {act:12s} n={len(rs)}  "
    for c in ["pos_err_cm", "blind_m", "err_pct_blind", "drift_y_cm", "head_err_per_m"]:
        vals = [abs(r[c]) for r in rs if c in r]
        if vals:
            sd = f" sd {st.stdev(vals):.1f}" if len(vals) > 1 else ""
            line += f"| {c} {st.mean(vals):.1f}{sd} "
    ratios = [r["err_vs_buf"] for r in rs if "err_vs_buf" in r]
    if ratios:
        bad = sum(x > 1 for x in ratios)
        line += f"| misleading {bad}/{len(ratios)} (worst {max(ratios):.2f}x buffer) "
    turned = sum(r["outcome"] == "turned" for r in rs)
    if act.endswith("turn"):
        line += f"| turned {turned}/{len(rs)} "
    return line


def pitch(groups):
    lines = []
    a, b = groups.get(("no-imu", "normal"), []), groups.get(("imu", "normal"), [])
    if a and b:
        ha, hb = mean_abs(a, "head_err_per_m"), mean_abs(b, "head_err_per_m")
        if ha is not None and hb is not None:
            lines.append(f'Pitch: "Adding a $22 gyro cut my heading drift from {ha:.1f} to {hb:.1f} deg per metre, '
                         f'and the stop-position error from {mean_abs(a, "pos_err_cm"):.1f} to {mean_abs(b, "pos_err_cm"):.1f} cm."')
        else:
            lines.append(f'Pitch: "Adding a $22 gyro cut the stop-position error from {mean_abs(a, "pos_err_cm"):.1f} '
                         f'to {mean_abs(b, "pos_err_cm"):.1f} cm."  (set CAR_LEN_M + rear_y_cm for the heading number)')
    a, b = groups.get(("no-imu", "covered"), []), groups.get(("imu", "covered"), [])
    if a and b and mean_abs(a, "err_pct_blind") is not None and mean_abs(b, "err_pct_blind") is not None:
        lines.append(f'Tunnel: "With the markers covered, the car drove {mean_abs(b, "blind_m"):.1f} m blind. '
                     f'With the gyro it drifted {mean_abs(b, "err_pct_blind"):.0f}% of that distance, '
                     f'without it {mean_abs(a, "err_pct_blind"):.0f}%."')
    for mode in ("imu", "no-imu"):
        rs = [r for (m, _), g in groups.items() if m == mode for r in g if "err_vs_buf" in r]
        if rs:
            ok = sum(r["err_vs_buf"] <= 1 for r in rs)
            lines.append(f'Integrity ({mode}): true error inside its own safety buffer in {ok}/{len(rs)} runs, '
                         f'worst {max(r["err_vs_buf"] for r in rs):.2f}x the buffer.')
    return lines


def main():
    table = RUNS / (sys.argv[1] if len(sys.argv) > 1 else "section8.csv")
    with open(table) as f:
        res = [analyse(m) for m in csv.DictReader(f) if m.get("run", "").strip()]
    cols = ["pos_err_cm", "lat_err_cm", "drift_y_cm", "gap_cm", "buffer_cm", "blind_m",
            "err_pct_blind", "err_vs_buf", "head_err_deg", "head_err_per_m"]
    print(f"{'run':26s} {'mode':6s} {'act':12s} {'outcome':8s}" + "".join(f"{c:>15s}" for c in cols))
    for r in res:
        print(f"{r['run']:26s} {r['mode']:6s} {r['act']:12s} {r['outcome']:8s}"
              + "".join(f"{r[c]:15.2f}" if c in ("blind_m", "err_vs_buf") and c in r
                        else f"{r[c]:15.1f}" if c in r else f"{'-':>15s}" for c in cols))
        if r["act"].startswith("covered") and not r["had_fix"]:
            print(f"  note: {r['run']} has no marker fix at all, blind_m counts from the first frame")
    print()
    groups = {}
    for r in res:
        groups.setdefault((r["mode"], r["act"]), []).append(r)
    for (mode, act), rs in sorted(groups.items()):
        print(summary_line(mode, act, rs))
    lines = pitch(groups)
    if lines:
        print()
        print("\n".join(lines))


if __name__ == "__main__":
    main()
