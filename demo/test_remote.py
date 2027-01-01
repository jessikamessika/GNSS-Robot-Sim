"""Tests for the phone remote (remote.py). No car needed: fake scripts stand in for the demo ones.

  python3 -m pytest -q demo/test_remote.py        (Mac: uv run pytest -q demo/test_remote.py)
"""
import json
import os
import sys
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import remote  # noqa: E402


def fake(code):
    """A Job whose every button runs this little Python program instead of the real script."""
    return remote.Job(command_for=lambda kind, argv: [sys.executable, "-u", "-c", code], holders_fn=lambda: [])


def wait_done(job, timeout=10):
    t0 = time.time()
    while job.running() or job.exit is None:
        if time.time() - t0 > timeout:
            raise AssertionError("job didn't finish")
        time.sleep(0.05)


def test_progress_line_is_overwritten():
    job = remote.Job()
    job._feed("start\n\rx 0.10")
    job._feed("\rx 0.20")
    job._feed("\rx 0.30\nSTOP\n")
    assert list(job.lines) == ["start", "x 0.30", "STOP"]


def test_runs_shows_output_and_takes_enter():
    job = fake("print('Press Enter to drive'); input(); print('driving'); raise SystemExit(3)")
    ok, _ = job.start("drive")
    assert ok
    time.sleep(0.5)
    assert job.send("")[0]
    wait_done(job)
    s = job.state()
    assert "driving" in s["lines"] and s["exit"] == 3 and not s["running"]


def test_one_job_at_a_time():
    job = fake("import time; time.sleep(5)")
    assert job.start("drive")[0]
    ok, msg = job.start("doctor")
    assert not ok and "STOP" in msg
    job.stop()


def test_stop_is_ctrl_c_and_the_script_cleans_up():
    called = []
    job = fake("import time\ntry:\n    time.sleep(30)\nexcept KeyboardInterrupt:\n    print('px.stop()')\n")
    job.start("drive")
    time.sleep(0.5)
    msg = job.stop(lambda: called.append(1))
    wait_done(job)
    assert msg == "stopped (Ctrl+C)" and "px.stop()" in job.state()["lines"] and not called


def test_stop_force_kills_a_stuck_script_then_motors_off(monkeypatch):
    monkeypatch.setattr(remote, "SIGINT_WAIT_S", 0.5)
    called = []
    job = fake("import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); print('hung', flush=True); time.sleep(30)")
    job.start("drive")
    time.sleep(0.5)
    assert job.stop(lambda: called.append(1)) == "force-killed, then motors off"
    assert called == [1] and not job.running()


def test_stop_with_nothing_running_still_sends_motors_off():
    called = []
    assert "motors off" in remote.Job().stop(lambda: called.append(1)) and called == [1]


def test_clock_left_alone_when_close():
    calls = []
    msg = remote.set_clock(1000.0 + 30, now=1000.0, runner=lambda *a, **k: calls.append(a))
    assert msg.startswith("clock ok") and not calls


def test_clock_set_from_phone_when_far_off():
    calls = []

    class R:
        returncode, stderr = 0, ""

    def runner(cmd, **k):
        calls.append(cmd)
        return R()
    msg = remote.set_clock(1_800_000_000.7, now=1_700_000_000.0, runner=runner)
    assert "set from phone" in msg
    assert calls == [["sudo", "-n", "/usr/local/sbin/picar-setclock", "1800000000"]]


def test_child_shim_fixes_getlogin_and_runs_script(tmp_path, monkeypatch, capsys):
    def no_login():
        raise OSError(6, "No such device or address")
    monkeypatch.setattr(os, "getlogin", no_login)
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "s.py"
    script.write_text("import os, sys; print('user', os.getlogin(), sys.argv[1:])")
    remote.run_child([str(script), "--mode", "stop"])
    out = capsys.readouterr().out
    assert "user " in out and "['--mode', 'stop']" in out


def test_every_button_points_at_a_real_script():
    for key, (label, (kind, argv)) in remote.ACTIONS.items():
        if kind == "py" and argv[0] not in remote.SNIPPETS:
            assert (remote.REPO / argv[0]).exists(), f"{key}: {argv[0]} missing"
    assert set(remote.MAIN + remote.MORE) == set(remote.ACTIONS)


def test_refuses_when_another_program_has_the_car():
    job = remote.Job(command_for=lambda kind, argv: [sys.executable, "-c", "pass"],
                     holders_fn=lambda: [{"pid": 4242, "cmd": "python3 demo/pi_drive.py", "devices": ["/dev/gpiochip0"]}])
    ok, msg = job.start("drive")
    assert not ok and "PID 4242" in msg and "Free the car" in msg and job.proc is None


def test_finds_a_python_script_holding_the_gpio(tmp_path):
    """Fake /proc: PID 100 = python holding the GPIO chip, 200 = PipeWire on the camera, 300 = nothing."""
    gpio, cam = tmp_path / "gpiochip0", tmp_path / "video0"
    gpio.touch(), cam.touch()
    for pid, cmd, target in [(100, b"python3\0demo/pi_drive.py", gpio), (200, b"wireplumber", cam), (300, b"python3", None)]:
        (tmp_path / "proc" / str(pid) / "fd").mkdir(parents=True)
        (tmp_path / "proc" / str(pid) / "cmdline").write_bytes(cmd)
        if target:
            os.symlink(target, tmp_path / "proc" / str(pid) / "fd" / "5")
    old = remote.HW_DEVICES
    remote.HW_DEVICES = (str(tmp_path / "gpiochip"), str(tmp_path / "video"))
    try:
        found = remote.hardware_holders(str(tmp_path / "proc"))
    finally:
        remote.HW_DEVICES = old
    assert [h["pid"] for h in found] == [100] and found[0]["cmd"] == "python3 demo/pi_drive.py"


def test_free_the_car_stops_a_stray_script_then_motors_off():
    import subprocess
    p = subprocess.Popen([sys.executable, "-c",
                          "import time\ntry:\n    time.sleep(30)\nexcept KeyboardInterrupt:\n    pass\n"])
    time.sleep(0.5)
    stops = []
    job = remote.Job(holders_fn=lambda: [{"pid": p.pid, "cmd": "python3 demo/pi_drive.py", "devices": []}],
                     motors_off_fn=lambda: stops.append(1))
    ok, msg = job.start("free")
    p.wait(5)
    assert ok and msg == "freed the car" and stops == [1]
    assert any("Ctrl+C sent to PID" in ln for ln in job.state()["lines"])


def test_gpio_busy_traceback_gets_a_hint():
    job = fake("import sys; print(\"lgpio.error: 'GPIO busy'\"); sys.exit(1)")
    job.start("markers")
    wait_done(job)
    assert remote.BUSY_HINT in job.state()["lines"]


@pytest.fixture
def server():
    job = fake("print('hello from the car')")
    stops = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), remote.make_handler(
        job, motors_off_fn=lambda: stops.append(1), clock_fn=lambda t: "clock ok"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", job, stops
    srv.shutdown()


def call(url, body=None):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_http_page_run_state_stop(server):
    base, job, stops = server
    code, page = call(base + "/")
    assert code == 200 and b"STOP" in page and b"Preflight check" in page
    assert call(base + "/api/run", {"key": "nope"})[0] == 400
    assert call(base + "/api/run", {"key": "doctor"})[0] == 200
    wait_done(job)
    code, body = call(base + "/api/state")
    assert "hello from the car" in json.loads(body)["lines"]
    code, body = call(base + "/api/stop", {})
    assert code == 200 and stops == [1]
    assert json.loads(call(base + "/api/clock", {"epoch_s": 1.0})[1])["msg"] == "clock ok"


def test_no_password_needed_when_config_is_writable(tmp_path):
    """Picarx()'s sudo chmod/chown is skipped if we can already use the file, and only then."""
    ran = []
    popen = remote.skip_needless_sudo(lambda cmd: ran.append(cmd))
    conf = tmp_path / "picar-x.conf"
    conf.write_text("x")
    popen(f"sudo chmod 777 {conf}")
    popen(f"sudo chown -R me:me {tmp_path}")
    popen("sudo chmod 777 /no/such/file")
    popen("sudo reboot")
    assert ran == ["true", "true", "sudo chmod 777 /no/such/file", "sudo reboot"]


# ---- Heartbeat stop (Dec 26) ----
CAR = "import time\ntry:\n    time.sleep(30)\nexcept KeyboardInterrupt:\n    print('px.stop()')\n"


def beat_for(job, client, seconds):
    t_end = time.time() + seconds
    while time.time() < t_end:
        job.beat(client)
        time.sleep(0.1)


def test_lost_link_stops_the_car_cleanly():
    job = fake(CAR)
    job.start("drive", client="phone")
    beat_for(job, "phone", 1.5)
    assert job.running()                         # longer than LINK_LOST_S, but the phone is there
    t0 = time.time()
    wait_done(job)
    took = time.time() - t0
    lines = job.state()["lines"]
    assert remote.LINK_LOST_S - 0.2 < took < remote.LINK_LOST_S + 0.5
    assert any("LINK LOST" in ln for ln in lines) and "px.stop()" in lines


def test_another_page_cannot_keep_the_car_going():
    job = fake(CAR)
    job.start("drive", client="phone")
    beat_for(job, "mac", remote.LINK_LOST_S + 0.7)
    assert not job.running()


def test_link_back_does_not_restart_the_car():
    job = fake(CAR)
    job.start("drive", client="phone")
    wait_done(job)
    beat_for(job, "phone", 0.5)
    assert not job.running()


def test_jobs_that_do_not_drive_need_no_heartbeat():
    job = fake(CAR)
    job.start("doctor", client="phone")
    time.sleep(remote.LINK_LOST_S + 0.5)
    assert job.running()
    job.stop()


def test_only_follow_me_keeps_going_without_the_phone():
    """The phone shows the marker instead of the page. STOP must still work when the page is back."""
    assert remote.NO_HEARTBEAT == {"follow"}
    job = fake(CAR)
    job.start("follow", client="phone")
    time.sleep(remote.LINK_LOST_S + 0.7)
    assert job.running() and not any("LINK LOST" in ln for ln in job.state()["lines"])
    assert job.stop() == "stopped (Ctrl+C)"
    wait_done(job)
    assert "px.stop()" in job.state()["lines"]


@pytest.mark.parametrize("key", sorted(remote.DRIVES - {"follow"}))
def test_every_other_drive_still_stops_when_the_phone_is_gone(key, monkeypatch):
    monkeypatch.setattr(remote, "LINK_LOST_S", 0.4)
    job = fake(CAR)
    job.start(key, client="phone")
    wait_done(job)
    assert any("LINK LOST" in ln for ln in job.state()["lines"])


def test_old_page_without_heartbeat_cannot_drive(server):
    base, job, _ = server
    code, body = call(base + "/api/run", {"key": "drive"})
    assert code == 409 and b"Reload" in body and job.proc is None
    assert call(base + "/api/beat", {"client": "x"})[0] == 200


def test_every_driving_button_is_covered():
    """Any button that runs a script which drives must be in DRIVES, or it has no link check."""
    drivers = {k for k, (_, (_, argv)) in remote.ACTIONS.items()
               if argv and argv[0] in ("demo/pi_drive.py", "demo/follow_me.py", "demo/sonar_mode.py")}
    assert drivers == remote.DRIVES


# ---- Live view (Dec 27) ----

def test_live_view_is_served_and_cleared_for_the_next_drive(server, tmp_path):
    base, job, _ = server
    job.view_file = str(tmp_path / "view")
    assert call(base + "/api/view?after=")[0] == 204
    (tmp_path / "view").write_bytes(b'{"seq": 5}\njpeg')
    assert call(base + "/api/view?after=") == (200, b'{"seq": 5}\njpeg')
    assert call(base + "/api/view?after=5")[0] == 204
    assert call(base + "/api/run", {"key": "battery"})[0] == 200       # no camera: the last picture stays
    wait_done(job)
    assert (tmp_path / "view").exists()
    assert call(base + "/api/run", {"key": "drive", "client": "phone"})[0] == 200
    assert not (tmp_path / "view").exists()


def test_only_scripts_with_a_view_are_told_where_to_put_it():
    code = "import os; print('view', os.environ.get('PICAR_VIEW'))"
    for key, want in (("sonar", remote.VIEW_FILE), ("battery", "None")):
        job = fake(code)
        job.start(key)
        wait_done(job)
        assert f"view {want}" in job.state()["lines"]


# ---- Calibration button (Dec 31) ----

@pytest.fixture
def calib_files(tmp_path, monkeypatch):
    monkeypatch.setattr(remote, "CALIB_FILE", tmp_path / "calib.json")
    monkeypatch.setattr(remote, "NUDGE_FILE", tmp_path / "camera_nudge.json")
    return remote.CALIB_FILE, remote.NUDGE_FILE


def save_calib(path, minutes_ago=0):
    t = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - 60 * minutes_ago))
    path.write_text(json.dumps({"time": t, "pan_left_deg": 25.04, "tilt_down_deg": 9.83}))


def test_result_card_goes_to_the_page_not_the_log():
    card = {"status": "pass", "title": "PASS: calibration saved", "rows": [["Camera points", "25.0° left"]], "notes": []}
    job = fake(f"import json; print('measuring'); print('@card ' + json.dumps({card!r})); print('@card oops')")
    job.start("calibrate")
    wait_done(job)
    time.sleep(0.1)
    s = job.state()
    assert s["card"] == card and "measuring" in s["lines"]
    assert [ln for ln in s["lines"] if ln.startswith("@card")] == ["@card oops"]     # not a card: shown as text
    job.start("battery")
    assert job.state()["card"] is None                                               # the next run clears it
    wait_done(job)


def test_half_a_card_is_never_shown_as_text():
    job = remote.Job()
    job._feed('@card {"title": "PA')
    assert job.state()["lines"] == [] and job.state()["card"] is None
    job._feed('SS"}\n')
    assert job.state()["card"] == {"title": "PASS"} and job.state()["lines"] == []


def test_calibration_line_under_the_button(calib_files):
    calib, nudge = calib_files
    assert "Never calibrated" in remote.calib_state()["text"]
    save_calib(calib, minutes_ago=12)
    s = remote.calib_state()
    assert s["text"] == "Calibrated 12 min ago: camera points 25.0° left, 9.8° down." and not s["warn"]
    save_calib(calib, minutes_ago=100)
    assert remote.calib_state()["warn"] and "again before a demo" in remote.calib_state()["text"]
    calib.write_text("{broken")
    assert "Never calibrated" in remote.calib_state()["text"]


def test_no_mat_drive_after_a_bump_until_calibrated(calib_files):
    calib, nudge = calib_files
    save_calib(calib)
    nudge.write_text('{"pan": 6.5, "tilt": 0.0}')
    os.utime(calib, (1000, 1000))                          # the bump came after the calibration
    s = remote.calib_state()
    assert s["blocked"] and s["bumped"] and "6.5" not in s["text"]
    for key in remote.MAT_DRIVES:
        job = fake(CAR)
        ok, msg = job.start(key, client="phone")
        assert not ok and "Calibrate camera" in msg and job.proc is None
    for key in ("sonar", "follow", "calibrate"):           # these don't use the mat calibration
        job = fake("pass")
        assert job.start(key, client="phone")[0]
        wait_done(job)
    save_calib(calib)                                      # found: newer than the bump
    job = fake("pass")
    assert not remote.calib_state()["blocked"] and job.start("drive", client="phone")[0]
    wait_done(job)


def test_calibration_buttons_never_drive_and_never_wait_for_enter():
    assert not remote.CALIB & remote.DRIVES
    assert remote.MAT_DRIVES == {"drive", "drive_stop", "drive_nomat", "drive_noimu", "drive_fox"}
    for key in remote.CALIB:
        argv = remote.ACTIONS[key][1][1]
        assert argv[0] == "demo/calibrate.py" and ("--yes" in argv or "--end-nudge" in argv)
