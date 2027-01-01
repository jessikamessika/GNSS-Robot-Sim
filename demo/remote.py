"""Phone remote for the PiCar-X: big buttons in your phone's browser, no Mac needed.

The Pi serves one web page. Each button runs one of the usual demo scripts on the Pi (the same
commands you type over SSH), and the page shows that script's output live. Big red STOP is
Ctrl+C for whatever is running.

Run it (normally the picar-remote service does this at boot, see install_remote.sh):
  python3 demo/remote.py              serve on port 8080
  python3 demo/remote.py --port 9000  another port

Open on the phone (phone hotspot ON before the car boots):
  http://picarx.local:8080    or    http://<Pi IP>:8080   (hostname -I on the Pi, or the hotspot's device list)

Only one script runs at a time (they share the camera and motors). Python standard library only.

Heartbeat stop: the page that started a drive keeps telling the Pi "I'm still here". If the Pi hears
nothing for LINK_LOST_S, it stops the car (same clean stop as the red button). Locking the phone or
switching to another app counts as a lost link too, because then nobody can reach STOP.
Follow me is the exception (NO_HEARTBEAT): the phone's own screen can be the marker, so the page is
hidden while the car drives. Taking the marker out of view is what stops the car there.

Live view: the script that has the camera leaves its latest picture + position in VIEW_FILE (see
live_view.py), and the page asks for it a few times a second. The heartbeat goes first: while a beat
isn't getting through, the page asks for no pictures. No stop depends on the view.

Result card: a script that prints one line "@card {json}" gets a big coloured box at the top of the page
instead of a line in the log: {"status": "pass" / "warn" / "fail", "title": "...", "rows": [[label, value]],
"notes": ["..."]}. Scripts only print it when PICAR_REMOTE is set. calibrate.py uses it.
"""
import argparse
import json
import os
import pwd
import re
import runpy
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEMO = Path(__file__).resolve().parent
REPO = DEMO.parent
PORT = 8080
MAX_LINES = 300          # lines of output the page keeps
CLOCK_FIX_S = 120        # Pi clock this far from the phone's = set it from the phone (e.g. no internet time yet)
SIGINT_WAIT_S = 3.0      # STOP: wait this long after Ctrl+C before force-killing
LINK_LOST_S = 1.0        # drives only: this long without a heartbeat from the phone = stop the car
VIEW_FILE = str(Path("/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()) / "picar-view")   # in memory
CALIB_FILE, NUDGE_FILE = DEMO / "calib.json", DEMO / "camera_nudge.json"     # same files as car_frame.py
CALIB_OLD_S = 3600       # older than this: the page says calibrate again (Dec 31: the camera slipped 6 deg in an hour)
CARD = "@card "          # a script's output line that starts like this is a result card, not text
HW_DEVICES = ("/dev/gpiochip", "/dev/video", "/dev/media")   # motors/servos (lgpio) and camera

# Small jobs that aren't scripts in demo/. Run inside the child shim below.
SNIPPETS = {
    "servos_straight": "from picarx import Picarx; px = Picarx(); px.stop(); px.set_cam_pan_angle(0); "
                       "px.set_cam_tilt_angle(0); px.set_dir_servo_angle(0); print('servos straight, motors off')",
    "motors_off": "from picarx import Picarx; px = Picarx(); px.stop(); px.set_dir_servo_angle(0); print('motors off')",
    "battery": "from robot_hat import ADC; print(round(ADC('A4').read_voltage() * 3, 2), 'V  "
               "(both HAT LEDs on = above 7.6 V, below 7.15 V = charge it)')",
}

# key: (button label, command). "py" commands run through the child shim; "sh" commands run as-is.
ACTIONS = {
    "doctor":      ("Preflight check", ("py", ["demo/doctor.py"])),
    "calibrate":   ("Calibrate camera", ("py", ["demo/calibrate.py", "--yes"])),
    "bump":        ("Bump the camera (hidden test)", ("py", ["demo/calibrate.py", "--yes", "--nudge"])),
    "bump_end":    ("End bump test", ("py", ["demo/calibrate.py", "--end-nudge"])),
    "calib_check": ("Check calibration (saves nothing)", ("py", ["demo/calibrate.py", "--yes", "--no-save"])),
    "drive":       ("Drive: turn onto Larkin", ("py", ["demo/pi_drive.py", "--no-stream"])),
    "drive_stop":  ("Drive: stop before the red line", ("py", ["demo/pi_drive.py", "--mode", "stop", "--no-stream"])),
    # Blind: no markers needed, drives the mat route from memory. The camera must still open.
    "drive_nomat": ("Drive: no mat (needs 1.5 m clear)", ("py", ["demo/pi_drive.py", "--no-start-check", "--no-stream"])),
    "follow":      ("Follow me (hold card ID 7)", ("py", ["demo/follow_me.py"])),
    "sonar":       ("Drive around by sonar (floor only)", ("py", ["demo/sonar_mode.py"])),
    "markers":     ("See markers (mat pose)", ("py", ["demo/pi_see_markers.py", "--pose"])),
    "drive_noimu": ("Drive without gyro", ("py", ["demo/pi_drive.py", "--no-imu", "--no-stream"])),
    "drive_fox":   ("Drive + Foxglove (waits for Enter)", ("py", ["demo/pi_drive.py"])),
    "stream":      ("Stream markers to Foxglove", ("py", ["demo/pi_stream_markers.py"])),
    "battery":     ("Battery voltage", ("py", ["battery"])),
    "straight":    ("Servos straight", ("py", ["servos_straight"])),
    "doctor_quick": ("Quick preflight", ("py", ["demo/doctor.py", "--quick"])),
    "git_pull":    ("git pull (hotspot only)", ("sh", ["git", "pull"])),
    "reboot":      ("Reboot Pi", ("sh", ["sudo", "-n", "/usr/sbin/reboot"])),
    "poweroff":    ("Shut down Pi", ("sh", ["sudo", "-n", "/usr/sbin/poweroff"])),
    "free":        ("Free the car (stop other scripts)", ("free", [])),
}
MAIN = ["doctor", "calibrate", "bump", "bump_end", "drive", "drive_stop", "drive_nomat", "follow", "sonar"]
DRIVES = {"drive", "drive_stop", "drive_nomat", "drive_noimu", "drive_fox", "follow", "sonar"}   # these need the heartbeat
NO_HEARTBEAT = {"follow"}      # ...except these: they stop by themselves when the marker is out of view
LIVE = DRIVES | {"markers", "calibrate", "bump", "calib_check"}    # these fill the live view
CALIB = {"calibrate", "bump", "bump_end", "calib_check"}           # these end with a result card
MAT_DRIVES = {k for k in DRIVES if ACTIONS[k][1][1][0] == "demo/pi_drive.py"}   # these trust the calibration
SMALL = {"bump", "bump_end"}   # main buttons drawn smaller
MORE = ["markers", "calib_check", "battery", "straight", "doctor_quick", "drive_noimu", "drive_fox", "stream",
        "free", "git_pull", "reboot", "poweroff"]
CONFIRM = {"free", "git_pull", "reboot", "poweroff"}
BUSY_HINT = "HINT: another program has the car. Press More -> Free the car (or Reboot Pi), then try again."


def child_command(kind, argv):
    if kind == "sh":
        return list(argv)
    return [sys.executable, "-u", str(Path(__file__).resolve()), "--child", *argv]


def skip_needless_sudo(popen=os.popen):
    """Picarx() runs `sudo chmod/chown` on its settings file every time, even when the file is
    already fine. From this page sudo can't ask for a password, so it only prints an error that
    looks like one is needed. Skip the command when we can already read and write the path."""
    def wrapped(cmd, *a, **k):
        parts = cmd.split()
        if parts[:2] in (["sudo", "chmod"], ["sudo", "chown"]) and os.access(parts[-1], os.R_OK | os.W_OK):
            return popen("true", *a, **k)
        return popen(cmd, *a, **k)
    return wrapped


def run_child(argv):
    """Runs inside the child process: patch what breaks without a login terminal, then run the script."""
    try:
        os.getlogin()
    except OSError:
        # Picarx() calls os.getlogin(), which fails under systemd (no login terminal). Same answer, safely.
        os.getlogin = lambda: pwd.getpwuid(os.getuid()).pw_name
    os.popen = skip_needless_sudo()
    os.chdir(REPO)
    sys.path.insert(0, str(DEMO))
    if argv[0] in SNIPPETS:
        exec(SNIPPETS[argv[0]], {"__name__": "__main__"})
        return
    sys.argv = list(argv)
    runpy.run_path(str(REPO / argv[0]), run_name="__main__")


def hardware_holders(proc_root="/proc", skip=()):
    """Other Python programs that have the car's GPIO or camera open (e.g. a script left running
    over SSH). Each holds the pins until it exits, so a new script gets 'GPIO busy'.
    Only processes we may look at (your own user) show up. Returns [{pid, cmd, devices}]."""
    out = []
    try:
        pids = [int(d) for d in os.listdir(proc_root) if d.isdigit()]
    except OSError:
        return out
    for pid in pids:
        if pid == os.getpid() or pid in skip:
            continue
        fd_dir = os.path.join(proc_root, str(pid), "fd")
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue
        held = set()
        for fd in fds:
            try:
                target = os.readlink(os.path.join(fd_dir, fd))
            except OSError:
                continue
            if target.startswith(HW_DEVICES):
                held.add(target)
        if not held:
            continue
        try:
            with open(os.path.join(proc_root, str(pid), "cmdline"), "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
        except OSError:
            cmd = ""
        if "python" in cmd:           # skip non-Python users of the camera (e.g. a desktop's PipeWire)
            out.append({"pid": pid, "cmd": cmd, "devices": sorted(held)})
    return out


def describe(holders):
    return "; ".join(f"PID {h['pid']}: {h['cmd'][:80]}" for h in holders)


def free_car(holders, wait_s=None, motors_off_fn=None):
    """Ctrl+C each holder, force-kill any that ignore it, then motors off. Returns log lines."""
    wait_s = SIGINT_WAIT_S if wait_s is None else wait_s
    lines = []
    if not holders:
        lines.append("no other program has the car")
    for h in holders:
        try:
            os.kill(h["pid"], signal.SIGINT)
            lines.append(f"Ctrl+C sent to PID {h['pid']}: {h['cmd'][:80]}")
        except ProcessLookupError:
            lines.append(f"PID {h['pid']} already gone")
        except PermissionError:
            lines.append(f"PID {h['pid']} belongs to another user: can't stop it. Reboot Pi instead.")
    t_end = time.time() + wait_s
    alive = [h["pid"] for h in holders]
    while alive and time.time() < t_end:
        time.sleep(0.1)
        alive = [p for p in alive if _alive(p)]
    for pid in alive:
        try:
            os.kill(pid, signal.SIGKILL)
            lines.append(f"PID {pid} ignored Ctrl+C: force-killed")
        except (ProcessLookupError, PermissionError):
            pass
    if holders and motors_off_fn:
        motors_off_fn()
        lines.append("motors off")
    return lines


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:                               # a zombie (exited, not yet reaped by its parent) is gone for us
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def read_view(path, after=""):
    """The live view's latest file -> (bytes, age in ms), or None if there's none newer than `after`."""
    try:
        with open(path, "rb") as f:
            body = f.read()
        seq = json.loads(body[:body.index(b"\n")])["seq"]      # when it was taken: ms on the Pi's uptime clock
    except (OSError, ValueError, KeyError):
        return None
    return None if str(seq) == after else (body, max(0, int(time.monotonic() * 1000) - seq))


def calib_state(now=None):
    """What the page says under the Calibrate button: {text, warn, bumped, blocked}. Never how big the bump is."""
    bumped = NUDGE_FILE.exists()
    try:
        c = json.loads(CALIB_FILE.read_text())
        age = (time.time() if now is None else now) - time.mktime(time.strptime(c["time"], "%Y-%m-%d %H:%M:%S"))
        points = f"camera points {c['pan_left_deg']:.1f}° left, {c['tilt_down_deg']:.1f}° down"
        found = not bumped or CALIB_FILE.stat().st_mtime >= NUDGE_FILE.stat().st_mtime       # same test as doctor.py
    except (OSError, ValueError, KeyError, TypeError):
        c, found = None, not bumped
    if not found:
        return {"text": "Camera bumped, not calibrated since. Driving on the mat is blocked until you calibrate.",
                "warn": True, "bumped": bumped, "blocked": True}
    if c is None:
        return {"text": "Never calibrated: drives use the servo settings.", "warn": True, "bumped": bumped, "blocked": False}
    when = "just now" if age < 90 else f"{age / 60:.0f} min ago" if age < 5400 else \
        f"{age / 3600:.0f} h ago" if age < 172800 else f"{age / 86400:.0f} days ago"
    old = age > CALIB_OLD_S
    return {"text": f"Calibrated {when}: {points}." + (" Calibrate again before a demo." if old else ""),
            "warn": old, "bumped": bumped, "blocked": False}


class Job:
    """The one script running now (or the last one), with its output."""

    def __init__(self, command_for=child_command, holders_fn=hardware_holders, motors_off_fn=None, view_file=VIEW_FILE):
        self.command_for = command_for
        self.holders_fn = holders_fn
        self.motors_off_fn = motors_off_fn
        self.view_file = view_file
        self.lock = threading.Lock()
        self.proc = None
        self.key = None
        self.lines = deque(maxlen=MAX_LINES)
        self.cur = ""               # line being printed now (pi_drive rewrites it with \r)
        self.overwrite = False
        self.card = None            # the result card the script sent, if any
        self.exit = None
        self.started = None
        self.client = None          # the page whose heartbeat this drive depends on (None = no check)
        self.last_beat = 0.0        # time.monotonic(), so setting the Pi's clock can't fake a lost link
        self.stop_lock = threading.Lock()

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, key, client=None):
        if ACTIONS[key][1][0] == "free":
            return self._free(key)
        with self.lock:
            if self.running():
                return False, f"{ACTIONS[self.key][0]} is still running: press STOP first"
            if key in MAT_DRIVES and calib_state()["blocked"]:
                return False, "The camera was bumped. Tap Calibrate camera first, or End bump test."
            label, (kind, argv) = ACTIONS[key]
            if kind == "py":
                holders = self.holders_fn()
                if holders:
                    return False, f"The car is in use by {describe(holders)}. Stop it there, or More -> Free the car."
            self.lines.clear()
            self.cur, self.overwrite, self.exit, self.card = "", False, None, None
            self.key, self.started = key, time.time()
            self.lines.append(f"$ {' '.join(argv)}")
            env = dict(os.environ, PYTHONUNBUFFERED="1", PICAR_REMOTE="1")
            if key in LIVE:
                env["PICAR_VIEW"] = self.view_file
                Path(self.view_file).unlink(missing_ok=True)      # don't show the last run as if it were this one
            self.proc = subprocess.Popen(
                self.command_for(kind, argv), cwd=REPO, env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                start_new_session=True)      # own process group (STOP hits the whole job), no terminal
            threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()
            self.client = client if key in DRIVES - NO_HEARTBEAT else None
            if self.client:
                self.last_beat = time.monotonic()
                threading.Thread(target=self._watch_link, args=(self.proc,), daemon=True).start()
            return True, f"started: {label}"

    def beat(self, client):
        """Heartbeat from a page. Only the page that started the drive counts: a second page left
        open on the Mac must not keep the car going after the phone is gone."""
        if client and client == self.client:
            self.last_beat = time.monotonic()

    def _watch_link(self, proc):
        """Runs beside each drive: stop the car once if the phone goes quiet. Never restarts it."""
        while proc.poll() is None:
            quiet = time.monotonic() - self.last_beat
            if quiet > LINK_LOST_S:
                with self.lock:
                    self.lines.append(f"LINK LOST: no phone heartbeat for {quiet:.1f} s. Stopping the car.")
                self.stop(self.motors_off_fn)
                return
            time.sleep(0.05)

    def _free(self, key):
        if self.running():
            return False, f"{ACTIONS[self.key][0]} is running from this page: press STOP instead"
        holders = self.holders_fn()
        lines = free_car(holders, motors_off_fn=self.motors_off_fn)   # outside the lock: can take seconds
        with self.lock:
            self.key, self.exit, self.card = key, 0, None
            self.lines.clear()
            self.lines.extend(["$ free the car", *lines])
        return True, "freed the car" if holders else "nothing to free"

    def _read(self, proc):
        while True:
            chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(1)
            if not chunk:
                break
            self._feed(chunk.decode("utf-8", "replace"))
        code = proc.wait()
        with self.lock:
            if self.cur:
                self._line(self.cur)
                self.cur = ""
            self.exit = code
            if code and any("GPIO busy" in ln or "Device or resource busy" in ln for ln in self.lines):
                self.lines.append(BUSY_HINT)
            self.lines.append(f"-- finished (exit {code}) --")

    def _feed(self, text):
        with self.lock:
            for piece in re.split(r"(\r\n|\n|\r)", text):
                if piece in ("\n", "\r\n"):
                    self._line(self.cur)
                    self.cur, self.overwrite = "", False
                elif piece == "\r":
                    self.overwrite = True          # next text replaces this line (progress line)
                elif piece:
                    self.cur = piece if self.overwrite else self.cur + piece
                    self.overwrite = False

    def _line(self, line):
        """One finished line of output: a result card, or text for the log."""
        if line.startswith(CARD):
            try:
                card = json.loads(line[len(CARD):])
                if isinstance(card, dict) and card.get("title"):
                    self.card = card
                    return
            except ValueError:
                pass                       # not a card after all: show it as text
        self.lines.append(line)

    def send(self, text):
        """Type a line into the running script (e.g. Enter for 'press Enter', or a distance)."""
        with self.lock:
            if not self.running():
                return False, "nothing is running"
            try:
                self.proc.stdin.write((text + "\n").encode())
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError):
                return False, "the script isn't reading input"
            self.lines.append(f"> {text}" if text else "> (Enter)")
            return True, "sent"

    def stop(self, motors_off=None):
        """Ctrl+C the job (its own finally: px.stop() runs). Force-kill if it ignores it, then motors off.
        One stop at a time: a second Ctrl+C could interrupt the script while it is stopping the motors."""
        with self.stop_lock:
            return self._stop(motors_off)

    def _stop(self, motors_off):
        proc = self.proc
        if proc is None or proc.poll() is not None:
            if motors_off:
                motors_off()
            return "nothing was running: sent motors off" if motors_off else "nothing was running"
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            return "already finished"
        try:
            proc.wait(SIGINT_WAIT_S)
            return "stopped (Ctrl+C)"
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        # Killed hard = its finally never ran. The Robot HAT keeps the last motor power, so turn it off.
        if motors_off:
            motors_off()
        return "force-killed, then motors off"

    def state(self):
        with self.lock:
            lines = list(self.lines) + ([self.cur] if self.cur and not self.cur.startswith(CARD) else [])
            return {"running": self.running(), "key": self.key,
                    "label": ACTIONS[self.key][0] if self.key else None,
                    "exit": self.exit, "lines": lines, "pi_time": time.time(),
                    "card": self.card, "calib": calib_state()}


def motors_off():
    subprocess.run(child_command("py", ["motors_off"]), cwd=REPO, stdin=subprocess.DEVNULL,
                   capture_output=True, timeout=20, start_new_session=True)


def set_clock(phone_epoch_s, now=None, runner=subprocess.run):
    """Set the Pi clock from the phone's if they differ by more than CLOCK_FIX_S. Returns a message."""
    now = time.time() if now is None else now
    off = phone_epoch_s - now
    if abs(off) <= CLOCK_FIX_S:
        return f"clock ok ({off:+.0f} s from phone)"
    r = runner(["sudo", "-n", "/usr/local/sbin/picar-setclock", str(int(phone_epoch_s))],
               capture_output=True, text=True)
    if r.returncode == 0:
        return f"clock was {off:+.0f} s off: set from phone"
    return f"clock is {off:+.0f} s off and couldn't be set (run install_remote.sh): {r.stderr.strip()[:120]}"


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
<title>PiCar-X</title><style>
body{margin:0;font-family:system-ui,sans-serif;background:#111;color:#eee;padding:12px 12px 110px}
h1{font-size:18px;margin:4px 0 10px}#st{font-size:14px;color:#aaa;margin-bottom:10px;min-height:1.2em}
button{width:100%;font-size:18px;padding:16px;margin:5px 0;border:0;border-radius:12px;background:#2b5;color:#fff}
button.more{background:#345;font-size:16px;padding:13px}button.warn{background:#863}
button:disabled{opacity:.45}#stop{position:fixed;left:12px;right:12px;bottom:12px;width:auto;
background:#d22;font-size:26px;font-weight:700;padding:22px}
pre{background:#000;color:#9f9;font-size:12px;padding:8px;border-radius:8px;height:38vh;overflow:auto;white-space:pre-wrap}
.row{display:flex;gap:6px}.row input{flex:1;font-size:17px;padding:10px;border-radius:10px;border:0}
.row button{width:auto;padding:10px 16px;font-size:16px;background:#456}
details summary{font-size:16px;padding:10px 0;color:#bbb}
#live{margin-bottom:10px}#live summary{padding:4px 0 8px}#cam{display:block;width:100%;aspect-ratio:4/3;background:#000;border-radius:8px 8px 0 0}
#map{display:block;width:100%;background:#1b1f27}#est{background:#1b1f27;border-radius:0 0 8px 8px;padding:6px 10px 9px;font-size:15px;line-height:1.4}
#card{border-radius:12px;padding:12px 14px;margin-bottom:10px;background:#333;border-left:10px solid #888}
#card.pass{background:#12381f;border-color:#3d6}#card.warn{background:#3b2c0c;border-color:#fb5}#card.fail{background:#451616;border-color:#f55}
#card b{display:block;font-size:22px;line-height:1.2;margin-bottom:6px}#card .r{display:flex;gap:10px;font-size:16px;padding:3px 0}
#card .r span:first-child{flex:0 0 36%;color:#bcc}#card p{font-size:14px;line-height:1.35;color:#ccc;margin:6px 0 0}
#cal{font-size:14px;color:#9c9;margin:0 2px 8px}#cal.warn{color:#fb5}
#est small{color:#9ab}#est b.bad{color:#f77}#live.old #cam{opacity:.45}#age.ok{color:#5d8}#age.bad{color:#fb5}</style></head><body>
<h1>PiCar-X remote</h1><div id="st">connecting...</div>
<div id="card" hidden></div>
<details id="live" open hidden><summary>Live view <span id="age"></span></summary>
<img id="cam" alt=""><canvas id="map"></canvas><div id="est"></div></details>
%MAIN%
<pre id="log"></pre>
<div class="row"><input id="txt" placeholder="type into the script (optional)">
<button onclick="send()">Enter</button></div>
<details><summary>More</summary>%MORE%</details>
<button id="stop" onclick="stopJob()">STOP</button>
<script>
const CONFIRM=%CONFIRM%,LIVE=%LIVE%,CALIB=%CALIB%;let busy=false,lastLen=-1,job=null,lines=[],beatOk=true;
const ME=Math.random().toString(36).slice(2)+Date.now().toString(36);
// Heartbeat: one request at a time, given up after 250 ms so a lost packet can't block the next one.
async function beat(){if(!document.hidden){const c=new AbortController(),t=setTimeout(()=>c.abort(),250);
try{await fetch('/api/beat',{method:'POST',body:JSON.stringify({client:ME}),signal:c.signal});beatOk=true}catch(e){beatOk=false}clearTimeout(t)}
setTimeout(beat,150)}
async function post(u,b){const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})});return r.json()}
async function run(k,label){if(CONFIRM.includes(k)&&!confirm(label+'?'))return;const r=await post('/api/run',{key:k,client:ME});note(r.msg);if(LIVE.includes(k)||CALIB.includes(k))scrollTo(0,0)}
async function stopJob(){note('stopping...');const r=await post('/api/stop');note(r.msg)}
async function send(){const t=document.getElementById('txt');const r=await post('/api/input',{text:t.value});t.value='';note(r.msg)}
let noteT=0;function note(m){document.getElementById('st').textContent=m;noteT=Date.now()}
async function poll(){try{const s=await (await fetch('/api/state')).json();const log=document.getElementById('log');
const atEnd=log.scrollTop+log.clientHeight>=log.scrollHeight-30;const txt=s.lines.join('\\n');
if(txt.length!==lastLen||log.textContent!==txt){log.textContent=txt;lastLen=txt.length;if(atEnd)log.scrollTop=log.scrollHeight}
busy=s.running;job=s.key;lines=s.lines;document.querySelectorAll('button.job').forEach(b=>b.disabled=busy);
showCard(s.card||(CALIB.includes(job)&&!busy&&s.exit!=null?{status:'fail',title:'No result',rows:[],
notes:[s.exit===130||s.exit===-2?'It was stopped before the end. Tap the button again.':'The script ended early. The reason is in the log below.']}:null));
el('cal').textContent=s.calib.text;el('cal').className=s.calib.warn?'warn':'';
el('b-bump').hidden=s.calib.bumped;el('b-bump_end').hidden=!s.calib.bumped;
if(Date.now()-noteT>4000)document.getElementById('st').textContent=s.running?('running: '+s.label):(s.label?('idle (last: '+s.label+', exit '+s.exit+')'):'idle')
}catch(e){document.getElementById('st').textContent='no connection to the car'}setTimeout(poll,700)}
// Result card (pass / warn / fail). Redrawn only when it changes.
let cardNow='';function showCard(c){const t=JSON.stringify(c);if(t===cardNow)return;cardNow=t;const e=el('card');e.textContent='';e.hidden=!c;if(!c)return;
const add=(to,tag,txt)=>{const n=document.createElement(tag);n.textContent=txt;to.append(n);return n};
e.className=c.status;add(e,'b',c.title);
for(const[k,v]of c.rows||[]){const r=add(e,'div','');r.className='r';add(r,'span',k);add(r,'span',v)}
for(const n of c.notes||[])add(e,'p',n)}
// Live view. One picture at a time, so late ones can't pile up, and none while the heartbeat isn't getting
// through: the heartbeat keeps the car driving, the picture is only for looking.
const el=i=>document.getElementById(i);let seq='',newAt=0,lag=0,view=null,camUrl='';
async function look(){const t0=performance.now(),live=busy&&LIVE.includes(job);
if(!document.hidden&&beatOk&&el('live').open){const c=new AbortController(),t=setTimeout(()=>c.abort(),1500);
try{const r=await fetch('/api/view?after='+seq,{signal:c.signal});
if(r.status===200){const b=new Uint8Array(await r.arrayBuffer()),n=b.indexOf(10);view=JSON.parse(new TextDecoder().decode(b.subarray(0,n)));
seq=view.seq;newAt=performance.now();lag=Number(r.headers.get('X-Age-Ms'))+newAt-t0;showView(b.subarray(n+1))}}catch(e){}clearTimeout(t)}
const quiet=(performance.now()-newAt)/1000,a=el('age');
a.className=live?(quiet<1?'ok':'bad'):'';
a.textContent=!live?'(last run)':quiet<1?'● live, '+(lag/1000).toFixed(1)+' s behind':'no new picture for '+quiet.toFixed(0)+' s';
el('live').classList.toggle('old',live&&quiet>=1);
setTimeout(look,live?Math.max(20,125-(performance.now()-t0)):500)}
function showView(jpg){el('live').hidden=false;const im=el('cam');im.style.display=jpg.length?'':'none';
if(jpg.length){const u=URL.createObjectURL(new Blob([jpg],{type:'image/jpeg'})),old=camUrl;camUrl=im.src=u;if(old)URL.revokeObjectURL(old)}
drawMap();const v=view,e=el('est');e.textContent='';
const add=(tag,txt,cls)=>{const n=document.createElement(tag);n.textContent=txt;if(cls)n.className=cls;e.append(n);return n};
let why=v.reason||'';if(why==='Ctrl+C')why=lines.some(l=>l.startsWith('LINK LOST'))?'phone link lost':'STOP pressed';
add('b',v.phase+(why?': '+why:''));e.append(document.createElement('br'));
const f=[];if(v.off_m!=null)f.push('could be off by '+Math.round(v.off_m*100)+' cm');
if(v.heading_deg!=null)f.push('heading '+Math.round(v.heading_deg)+'°');if(v.info)f.push(v.info);
if(!v.info&&v.phase!=='stopped')f.push(v.ids.length?'sees marker '+v.ids.join(', '):'sees no marker');
add('span',f.join(' · '));if(v.rejected.length){e.append(' · ');add('b','ignoring marker '+v.rejected.join(', '),'bad')}
if(v.ellipse){e.append(document.createElement('br'));add('small','Blue ellipse: where the car could be (3σ).'+(v.limit_m?' It stops when that reaches the dashed circle.':''))}}
// Map. The mat is drawn as printed (driving direction to the right), an empty floor with "ahead" up.
function drawMap(){const v=view,c=el('map'),m=v.map;if(!m&&!v.ellipse){c.style.display='none';return}c.style.display='';
const turn=m?(x,y)=>[x,y]:(x,y)=>[-y,x];let lo,hi;
if(m){lo=[-.04,-.04];hi=[m.size[0]+.04,m.size[1]+.04]}else{const r=Math.max(v.ellipse[0],v.limit_m||0)+.05;
const p=v.trail.map(q=>turn(...q)),q=turn(v.x,v.y);p.push([-.5,-.2],[.5,.8],[q[0]-r,q[1]-r],[q[0]+r,q[1]+r]);
lo=[0,1].map(i=>Math.min(...p.map(a=>a[i])));hi=[0,1].map(i=>Math.max(...p.map(a=>a[i])))}
const W=c.clientWidth,H=m?W*(hi[1]-lo[1])/(hi[0]-lo[0]):Math.min(W*.8,320),d=window.devicePixelRatio||1;
c.style.height=H+'px';c.width=W*d;c.height=H*d;const g=c.getContext('2d');g.scale(d,d);
const s=Math.min(W/(hi[0]-lo[0]),H/(hi[1]-lo[1])),ox=(W-s*(hi[0]-lo[0]))/2,oy=(H-s*(hi[1]-lo[1]))/2;
const P=(x,y)=>{const t=turn(x,y);return[ox+(t[0]-lo[0])*s,H-oy-(t[1]-lo[1])*s]};
const poly=(pts,fill,line)=>{g.beginPath();pts.forEach(q=>g.lineTo(...P(...q)));g.closePath();if(fill){g.fillStyle=fill;g.fill()}if(line){g.strokeStyle=line;g.stroke()}};
g.font='11px system-ui';g.textAlign='center';g.textBaseline='middle';g.lineWidth=1;
if(m){const[w,h]=m.size,[a,b]=m.turn_zone_x;poly([[0,0],[w,0],[w,h],[0,h]],'#2a3140','#566');
poly([[a,.05],[b,.05],[b,.21],[a,.21]],'rgba(60,200,110,.3)');poly(m.red_zone,'rgba(230,50,50,.75)');
for(const[i,q]of Object.entries(m.markers)){const[X,Y]=P(...q),bad=v.rejected.includes(+i),on=v.ids.includes(+i);
g.fillStyle=bad?'#e33':on?'#3d6':'#ddd';g.fillRect(X-8,Y-8,16,16);g.fillStyle='#000';g.fillText(i,X,Y)}
const[X,Y]=P(...m.start);g.strokeStyle='#889';g.strokeRect(X-6,Y-6,12,12)}
else{const[X,Y]=P(0,0);g.strokeStyle='#ccc';g.beginPath();g.moveTo(X-7,Y);g.lineTo(X+7,Y);g.moveTo(X,Y-7);g.lineTo(X,Y+7);g.stroke();
g.fillStyle='#9ab';g.fillText('start',X+24,Y+2);g.beginPath();g.moveTo(12,H-12);g.lineTo(12+s*.5,H-12);g.stroke();g.fillText('0.5 m',12+s*.25,H-22)}
if(!v.ellipse)return;
g.strokeStyle='#7cf';g.lineWidth=2;g.beginPath();v.trail.forEach(q=>g.lineTo(...P(...q)));g.lineTo(...P(v.x,v.y));g.stroke();
const[X,Y]=P(v.x,v.y),off=m?0:90,rad=a=>-(a+off)*Math.PI/180;
g.beginPath();g.ellipse(X,Y,v.ellipse[0]*s,v.ellipse[1]*s,rad(v.ellipse[2]),0,7);g.fillStyle='rgba(70,150,255,.35)';g.fill();g.stroke();
if(v.limit_m){g.setLineDash([5,5]);g.strokeStyle='#fb5';g.beginPath();g.arc(X,Y,v.limit_m*s,0,7);g.stroke();g.setLineDash([])}
g.save();g.translate(X,Y);g.rotate(rad(v.heading_deg||0));g.fillStyle='#ffd21f';g.beginPath();g.moveTo(9,0);g.lineTo(-6,6);g.lineTo(-3,0);g.lineTo(-6,-6);g.fill();g.restore()}
look();
post('/api/clock',{epoch_s:Date.now()/1000}).then(r=>note(r.msg)).catch(()=>{});poll();beat();
</script></body></html>"""


def render_page():
    def buttons(keys, cls):
        return "\n".join(
            f'<button id="b-{k}" class="job {"more" if k in SMALL else cls}" '
            f'onclick="run(\'{k}\',\'{ACTIONS[k][0]}\')">{ACTIONS[k][0]}</button>'
            + ('<div id="cal"></div>' if k == "calibrate" else "")
            for k in keys)
    more = buttons([k for k in MORE if k not in CONFIRM], "more") + buttons([k for k in MORE if k in CONFIRM], "warn")
    return (PAGE.replace("%MAIN%", buttons(MAIN, "")).replace("%MORE%", more)
            .replace("%CONFIRM%", json.dumps(sorted(CONFIRM))).replace("%LIVE%", json.dumps(sorted(LIVE)))
            .replace("%CALIB%", json.dumps(sorted(CALIB))))


def make_handler(job, motors_off_fn=motors_off, clock_fn=set_clock):
    page = render_page().encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json", extra=None):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path.startswith("/api/state"):
                self._send(200, job.state())
            elif self.path.startswith("/api/view"):
                view = read_view(job.view_file, self.path.partition("after=")[2])
                if view:
                    self._send(200, view[0], "application/octet-stream", {"X-Age-Ms": str(view[1])})
                else:
                    self._send(204, b"")
            else:
                self._send(404, {"msg": "not found"})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            except (ValueError, json.JSONDecodeError):
                return self._send(400, {"msg": "bad request"})
            if self.path == "/api/run":
                key = body.get("key")
                if key not in ACTIONS:
                    return self._send(400, {"msg": f"unknown action {key!r}"})
                client = str(body.get("client") or "")[:64]
                if key in DRIVES and not client:      # page opened before the heartbeat existed
                    return self._send(409, {"msg": "Reload this page first (it has no heartbeat)"})
                ok, msg = job.start(key, client)
                return self._send(200 if ok else 409, {"msg": msg})
            if self.path == "/api/beat":
                job.beat(str(body.get("client") or "")[:64])
                return self._send(200, {})
            if self.path == "/api/stop":
                return self._send(200, {"msg": job.stop(motors_off_fn)})
            if self.path == "/api/input":
                ok, msg = job.send(str(body.get("text", ""))[:200])
                return self._send(200 if ok else 409, {"msg": msg})
            if self.path == "/api/clock":
                try:
                    return self._send(200, {"msg": clock_fn(float(body["epoch_s"]))})
                except (KeyError, TypeError, ValueError):
                    return self._send(400, {"msg": "need epoch_s"})
            self._send(404, {"msg": "not found"})

    return Handler


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        return run_child(sys.argv[2:])
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args()
    job = Job(motors_off_fn=motors_off)
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(job))
    print(f"PiCar-X remote on port {args.port}: http://picarx.local:{args.port} "
          f"or http://<hostname -I>:{args.port}", flush=True)

    def shutdown(*_):
        job.stop(motors_off)
        threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, shutdown)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        job.stop(motors_off)


if __name__ == "__main__":
    main()
