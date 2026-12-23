"""Tests for compare_runs.py with made-up run CSVs (no car).
Run: python3 -m pytest demo/test_compare_runs.py -q"""
import csv

import compare_runs as cr

HEAD = ["t", "phase", "x", "y", "buffer_m", "heading_deg", "heading_sigma_deg", "n_seen", "used", "backsight"]


def write_run(path, xs, ys, used_at, buffer_end, phases=None, heading_end=0.0):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEAD)
        for i, (x, y) in enumerate(zip(xs, ys)):
            ph = phases[i] if phases else "straight"
            buf = buffer_end if i == len(xs) - 1 else 0.02
            h = heading_end if i == len(xs) - 1 else 0.0
            w.writerow([i * 0.1, ph, x, y, buf, h, 1.0, 1, "0" if i in used_at else "", ""])


def test_blind_distance_counts_from_last_fix(tmp_path, monkeypatch):
    monkeypatch.setattr(cr, "RUNS", tmp_path)
    xs = [0.35 + 0.1 * i for i in range(10)]          # 0.35 .. 1.25
    write_run(tmp_path / "a.csv", xs, [0.25] * 10, used_at={0, 3}, buffer_end=0.10)
    r = cr.analyse({"run": "a.csv", "mode": "imu", "act": "covered",
                    "cam_x_cm": "125", "cam_y_cm": "27", "rear_y_cm": "27"})
    assert abs(r["blind_m"] - 0.6) < 1e-6            # last fix at x 0.65, stop at 1.25
    assert abs(r["pos_err_cm"] - 2.0) < 1e-6
    assert abs(r["err_pct_blind"] - 2.0 / 0.6) < 1e-6
    assert abs(r["err_vs_buf"] - 0.2) < 1e-6
    assert r["outcome"] == "stopped"


def test_misleading_when_error_beats_buffer(tmp_path, monkeypatch):
    monkeypatch.setattr(cr, "RUNS", tmp_path)
    write_run(tmp_path / "b.csv", [0.35, 0.8, 1.3], [0.25, 0.30, 0.35], used_at={0}, buffer_end=0.079)
    r = cr.analyse({"run": "b.csv", "mode": "no-imu", "act": "normal",
                    "cam_x_cm": "130.3", "cam_y_cm": "45.8", "rear_y_cm": "38.8"})
    assert r["err_vs_buf"] > 1                       # 10.8 cm error vs 7.9 cm buffer
    lines = cr.pitch({("no-imu", "normal"): [r]})
    assert any("0/1 runs" in s for s in lines)


def test_turn_outcome_and_no_fix(tmp_path, monkeypatch):
    monkeypatch.setattr(cr, "RUNS", tmp_path)
    write_run(tmp_path / "c.csv", [0.35, 0.97, 1.1, 1.2], [0.25, 0.25, 0.2, 0.1], used_at=set(),
              buffer_end=0.11, phases=["straight", "turning", "turning", "stopped"], heading_end=-70)
    r = cr.analyse({"run": "c.csv", "mode": "imu", "act": "covered-turn",
                    "cam_x_cm": "121", "cam_y_cm": "9", "rear_y_cm": "26"})
    assert r["outcome"] == "turned" and not r["had_fix"]
    assert "head_err_deg" in r                       # asin clamps, no math error on a big turn
