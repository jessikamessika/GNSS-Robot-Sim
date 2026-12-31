"""Tests for doctor.py's rules (no hardware). Run: python3 -m pytest demo/test_doctor.py -q"""
import numpy as np

import doctor as d


def test_throttled_clean_now_and_past():
    assert d.throttled_status(0x0)["status"] == d.PASS
    assert d.throttled_status(0x50000)["status"] == d.WARN      # under-voltage + throttling since boot
    r = d.throttled_status(0x50005)                              # under-voltage + throttled NOW
    assert r["status"] == d.FAIL and "under-voltage NOW" in r["msg"]


def test_cpu_temp_limits():
    assert d.cpu_temp_status(55)["status"] == d.PASS
    assert d.cpu_temp_status(74)["status"] == d.WARN
    assert d.cpu_temp_status(82)["status"] == d.FAIL
    assert d.cpu_temp_status(None)["status"] == d.WARN


def test_battery():
    assert d.battery_status(8.1)["status"] == d.PASS
    assert d.battery_status(7.0)["status"] == d.WARN
    assert d.battery_status(6.3)["status"] == d.FAIL
    assert d.battery_status(None)["status"] == d.WARN
    r = d.battery_status(7.6, cal_volts=8.05)                    # 0.45 V below calibration
    assert r["status"] == d.WARN and "-6% speed" in r["msg"]


def test_imu_still_vs_baseline():
    assert d.imu_status(0.90, 0.07)["status"] == d.PASS
    assert d.imu_status(1.6, 0.07)["status"] == d.WARN             # bias moved
    assert d.imu_status(0.90, 0.5)["status"] == d.WARN             # vibrating / loose


def test_brightness_and_fps():
    assert d.brightness_status(30)["status"] == d.WARN
    assert d.brightness_status(120)["status"] == d.PASS
    assert d.brightness_status(230)["status"] == d.WARN
    assert d.fps_status(19)["status"] == d.PASS
    assert d.fps_status(12)["status"] == d.WARN
    assert d.fps_status(5)["status"] == d.FAIL


def test_check_bar_uses_mat_spacing():
    mat = {0: np.array([0.548, 0.391]), 1: np.array([0.798, 0.391]), 2: np.array([1.049, 0.391])}
    assert d.spacing_status({(0, 1): 0.253}, mat)["status"] == d.PASS   # Dec 19: 0.253 vs 0.250
    r = d.spacing_status({(0, 1): 0.253, (1, 2): 0.280}, mat)          # 1-2 is 0.251 on the mat
    assert r["status"] == d.FAIL and r["msg"].startswith("1-2")
    assert d.spacing_status({}, mat)["status"] == d.WARN


def test_ultrasonic_no_echo_is_a_warning():
    assert d.ultrasonic_status([-2] * 10)["status"] == d.WARN
    assert d.ultrasonic_status([-2, 11.2, 10.8])["status"] == d.PASS


def test_clock():
    assert d.clock_status(True, 2026)["status"] == d.PASS
    assert d.clock_status(False, 2026)["status"] == d.WARN       # AP mode: no internet time
    assert d.clock_status(None, 1970)["status"] == d.FAIL


def test_summarize_fails_only_on_fail():
    assert d.summarize([d.check("a", d.PASS, ""), d.check("b", d.WARN, "")])
    assert not d.summarize([d.check("a", d.PASS, ""), d.check("b", d.FAIL, "")])


def test_cal_volts_reads_pi_drive_setting():
    assert d.cal_volts() is None          # pi_drive.py has CAL_VOLTS = None today


def test_sudo_ok_without_a_terminal(monkeypatch):
    """Phone remote: no terminal, so a sudo prompt can't freeze anything. Not a FAIL."""
    import io
    monkeypatch.setattr(d.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 1})())
    monkeypatch.setattr(d.sys, "stdin", io.StringIO(""))
    assert d.probe_sudo()["status"] == d.PASS


def test_camera_mount_line():
    settings = (-25, -20)
    good = {"pan_setting": -25, "tilt_setting": -20, "pan_left_deg": 25.3, "tilt_down_deg": 20.4,
            "rms_px": 0.4, "time": "2026-12-30 10:00:00"}
    assert d.calib_status(good, settings, nudged_since=False)["status"] == d.PASS
    assert d.calib_status(None, settings, nudged_since=False)["status"] == d.WARN
    assert d.calib_status({**good, "pan_setting": -30}, settings, False)["status"] == d.WARN
    r = d.calib_status(good, settings, nudged_since=True)
    assert r["status"] == d.WARN and r["msg"] == "camera was nudged since the last calibration"   # no amount
