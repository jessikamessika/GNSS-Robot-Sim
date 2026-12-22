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
    return remote.Job(command_for=lambda kind, argv: [sys.executable, "-u", "-c", code])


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
