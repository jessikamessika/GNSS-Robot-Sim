"""Preflight check for the PiCar-X: "is this site and this car ready to drive?"

Run over SSH on the car, from the repo root, before a demo (or after anything weird):
  sudo -v                          first, so Picarx() can't freeze SSH with a password prompt
  python3 demo/doctor.py           full check (moves the camera to the mat pose, no driving)
  python3 demo/doctor.py --quick   no camera, servos or ultrasonic (pi_drive.py runs this itself)
  python3 demo/doctor.py --no-imu  skip the gyro checks

Each line is PASS, WARN or FAIL, and every WARN/FAIL says how to fix it. The report is also
saved to demo/runs/doctor-<time>.txt so you can compare venues. Exit code 1 = a FAIL.

Thresholds marked [My read] are starting points: tune them from your own doctor reports.
"""
import argparse
import importlib
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
REPO = Path(__file__).resolve().parents[1]
RUNS = Path(__file__).parent / "runs"

# What "normal" looked like on Jess's car (Dec 19 2026 measurements)
IMU_BIAS_DPS = 0.904       # imu.py --still, DLPF on
IMU_NOISE_DPS = 0.070
FOX_PORT = 8765
# WHO_AM_I: 0x68 on a genuine MPU-6050. Jess's GY-521 answers 0x74 (a clone; Dec 21 2026),
# and its gyro passed imu.py --check (+89.4 deg left turn) and the still test, so it counts as normal.
IMU_IDS_OK = (0x68, 0x74)


def check(name, status, msg, fix=""):
    return {"name": name, "status": status, "msg": msg, "fix": fix}


# ---- Pure rules (no hardware): these are what test_doctor.py tests ----------------------------

def throttled_status(value):
    """vcgencmd get_throttled bits (Raspberry Pi docs): 0 under-voltage now, 2 throttled now,
    3 soft temp limit now; 16/18/19 = the same things happened since boot."""
    now = {0: "under-voltage NOW", 1: "CPU speed capped NOW", 2: "throttled NOW", 3: "soft temp limit NOW"}
    past = {16: "under-voltage since boot", 17: "speed capped since boot",
            18: "throttled since boot", 19: "soft temp limit since boot"}
    hits_now = [t for b, t in now.items() if value >> b & 1]
    hits_past = [t for b, t in past.items() if value >> b & 1]
    if hits_now:
        return check("power/throttle", FAIL, f"0x{value:x}: " + ", ".join(hits_now),
                     "Under-voltage = battery low or a bad cable: charge the 18650s. Throttled = too hot: let it cool, add airflow.")
    if hits_past:
        return check("power/throttle", WARN, f"0x{value:x}: " + ", ".join(hits_past),
                     "It happened earlier this boot. If you just charged/cooled it, reboot and re-run to clear.")
    return check("power/throttle", PASS, "0x0: no under-voltage or throttling since boot")


def cpu_temp_status(c):
    # Raspberry Pi 5 starts throttling at 80 C (soft limit), harder at 85 C (raspberrypi.com, heating and cooling Pi 5)
    if c is None:
        return check("cpu temp", WARN, "couldn't read", "Run: vcgencmd measure_temp")
    if c >= 80:
        return check("cpu temp", FAIL, f"{c:.0f} C: throttling (soft limit 80 C)", "Let it cool; don't leave it in the sun or a closed bag.")
    if c >= 70:
        return check("cpu temp", WARN, f"{c:.0f} C: close to the 80 C throttle limit", "Give it airflow before a long demo.")
    return check("cpu temp", PASS, f"{c:.0f} C")


def battery_status(v, cal_volts=None):
    """2 x 18650 in series: ~8.4 V full, ~7.4 V nominal. Limits are [My read]: tune them."""
    if v is None:
        return check("battery", WARN, "couldn't read the Robot HAT ADC", "Is robot_hat installed? Is the HAT seated?")
    if v < 6.6:
        return check("battery", FAIL, f"{v:.2f} V: nearly empty", "Charge the 18650s before driving.")
    if cal_volts and abs(v - cal_volts) > 0.3:
        pct = (v / cal_volts - 1) * 100
        return check("battery", WARN, f"{v:.2f} V vs {cal_volts:.2f} V at speed calibration ({pct:+.0f}% speed)",
                     "pi_drive.py scales speed by voltage, but re-run --speed-test if stops land off.")
    if v < 7.15:
        return check("battery", WARN, f"{v:.2f} V: low, speed calibration won't hold", "Charge soon.")
    return check("battery", PASS, f"{v:.2f} V")


def imu_status(bias_dps, noise_dps):
    """Compare a 2 s still reading with the Dec 19 baseline. Tolerances are [My read]."""
    msg = f"bias {bias_dps:+.3f} deg/s (normal {IMU_BIAS_DPS:+.3f}), noise {noise_dps:.3f} deg/s (normal {IMU_NOISE_DPS:.3f})"
    if noise_dps > 3 * IMU_NOISE_DPS + 0.05:
        return check("imu still test", WARN, msg + ": noisy",
                     "Was the car moving or vibrating? Keep it still. Otherwise check the IMU is screwed/taped down firmly.")
    if abs(bias_dps - IMU_BIAS_DPS) > 0.5:
        return check("imu still test", WARN, msg + ": bias moved",
                     "Bias drifts with temperature; pi_drive.py re-calibrates it at start, so OK if the car sits still then.")
    return check("imu still test", PASS, msg)


def brightness_status(mean_gray):
    """Average image brightness 0-255. Limits are [My read] from typical ArUco behaviour."""
    if mean_gray < 50:
        return check("camera light", WARN, f"mean brightness {mean_gray:.0f}/255: dark",
                     "Dim venue: move under a light or turn one on. Dark frames blur and lose markers.")
    if mean_gray > 210:
        return check("camera light", WARN, f"mean brightness {mean_gray:.0f}/255: very bright",
                     "Glare on the glossy mat? Rotate the mat away from the window or spotlight.")
    return check("camera light", PASS, f"mean brightness {mean_gray:.0f}/255")


def fps_status(fps):
    if fps < 10:
        return check("camera fps", FAIL, f"{fps:.1f} fps", "Too slow to drive on (normally ~19). Is the CPU throttled? Other scripts running? (`pgrep -af python`)")
    if fps < 15:
        return check("camera fps", WARN, f"{fps:.1f} fps", "Slower than normal (~19). Close other scripts; check temp.")
    return check("camera fps", PASS, f"{fps:.1f} fps")


def spacing_status(pairs, mat_markers, tol_m=0.015):
    """pairs: {(id_a, id_b): measured_m}; mat_markers: {id: (x, y)} as load_mat() gives.
    Compare the camera's 3D spacing with the tape-measured mat.json spacing."""
    if not pairs:
        return check("check bar", WARN, "need 2 markers in view", "Put the car in the start box (IDs 0 and 1 should be visible).")
    worst = None
    for (a, b), d in pairs.items():
        truth = float(np.hypot(*np.subtract(mat_markers[a], mat_markers[b])))
        err = d - truth
        if worst is None or abs(err) > abs(worst[2]):
            worst = (f"{a}-{b}", d, err)
    name, d, err = worst
    msg = f"{name}: {d:.3f} m, error {err*100:+.1f} cm"
    if abs(err) > tol_m:
        return check("check bar", FAIL, msg, "F_PX, SIDE_M or the camera pose is off: re-run pi_see_markers.py --spacing, recalibrate F_PX if needed.")
    return check("check bar", PASS, msg)


def ultrasonic_status(readings):
    ok = [r for r in readings if r > 0]
    if not ok:
        return check("ultrasonic", WARN, f"no echo in {len(readings)} reads (-1/-2 = no echo)",
                     "Normal with nothing ahead, but the backup stop can't see anything. Test: hand 10 cm in front, re-run.")
    return check("ultrasonic", PASS, f"{len(ok)}/{len(readings)} echoes, nearest {min(ok):.0f} cm")


def clock_status(ntp_synced, year):
    if year < 2026:
        return check("clock", FAIL, f"system year is {year}", "Clock is wrong, so log times are too. From the Mac: see the fix under 'Clock' in the quick start.")
    if ntp_synced is False:
        return check("clock", WARN, "not time-synced (no internet time yet)",
                     "Log times may drift from the Mac's. Fine for one run; set the time from the Mac if you compare logs (quick start, 'Clock').")
    return check("clock", PASS, "time-synced" if ntp_synced else f"year {year} (sync status unknown)")


def summarize(results):
    """True if no FAIL."""
    return not any(r["status"] == FAIL for r in results)


# ---- Hardware/OS probes ----------------------------------------------------------------------

def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def probe_sudo():
    if subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode == 0:
        return check("sudo cached", PASS, "sudo won't prompt")
    if not sys.stdin.isatty():
        # Phone remote (remote.py) or any run without a terminal: sudo fails at once instead of
        # prompting, so nothing can freeze. Picarx() only uses sudo to re-chmod/chown its config
        # file (robot_hat fileDB), which already has the right mode from earlier runs.
        return check("sudo cached", PASS, "no terminal (phone remote): sudo can't prompt or freeze")
    return check("sudo cached", FAIL, "sudo would ask for a password inside Picarx()",
                 "Run `sudo -v` first (the prompt freezes SSH: if frozen, press Enter then ~.)")


def probe_os():
    codename = ""
    for line in Path("/etc/os-release").read_text().splitlines() if Path("/etc/os-release").exists() else []:
        if line.startswith("VERSION_CODENAME="):
            codename = line.split("=", 1)[1]
    try:
        import cv2
    except ImportError:
        return check("os/opencv", FAIL, f"{codename}: OpenCV missing", "sudo apt install python3-opencv")
    has = hasattr(cv2, "aruco") and hasattr(cv2.aruco, "ArucoDetector")
    if not has:
        return check("os/opencv", FAIL, f"{codename}, OpenCV {cv2.__version__}: no ArucoDetector",
                     "Bookworm's OpenCV 4.6 is too old: reflash Trixie (OpenCV 4.10).")
    return check("os/opencv", PASS, f"{codename or '?'}, OpenCV {cv2.__version__}")


def probe_modules():
    need = ["numpy", "shapely", "smbus2", "picamera2", "robot_hat", "picarx"]
    missing = []
    for m in need:
        try:
            importlib.import_module(m)
        except Exception:
            missing.append(m)
    out = [check("python packages", FAIL if missing else PASS,
                 ("missing: " + ", ".join(missing)) if missing else "all present",
                 "Install on the phone hotspot (the AP has no internet). See the SD card setup guide." if missing else "")]
    try:
        importlib.import_module("foxglove")
        out.append(check("foxglove", PASS, "foxglove-sdk installed"))
    except Exception:
        out.append(check("foxglove", WARN, "foxglove-sdk missing: no live stream",
                         "sudo pip3 install foxglove-sdk --break-system-packages (on the hotspot)"))
    return out


def probe_power():
    raw = sh("vcgencmd get_throttled")                     # "throttled=0x0"
    out = []
    try:
        out.append(throttled_status(int(raw.split("=")[1], 16)))
    except (IndexError, ValueError):
        out.append(check("power/throttle", WARN, f"couldn't read ({raw or 'no vcgencmd'})", "Run: vcgencmd get_throttled"))
    try:
        c = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except (OSError, ValueError):
        c = None
    out.append(cpu_temp_status(c))
    out.append(battery_status(battery_volts(), cal_volts()))
    return out


def battery_volts():
    """Same reading as pi_drive.battery_volts(): Robot HAT ADC A4 x3. None if unreadable."""
    try:
        from robot_hat import ADC
        return round(ADC("A4").read_voltage() * 3, 2)
    except Exception:
        return None


def cal_volts():
    """CAL_VOLTS from pi_drive.py, read as text (importing pi_drive would pull in the camera)."""
    for line in (Path(__file__).parent / "pi_drive.py").read_text().splitlines():
        if line.startswith("CAL_VOLTS"):
            try:
                return float(line.split("=")[1].split("#")[0])
            except ValueError:
                return None          # CAL_VOLTS = None
    return None


def calib_status(calib, settings, nudged_since):
    """calib: calib.json as a dict or None. settings: today's (PAN_SETTING, TILT_SETTING).
    nudged_since: the camera_nudge.json file is newer than calib.json. Never says by how much."""
    if nudged_since:
        return check("camera mount", WARN, "camera was nudged since the last calibration",
                     "python3 demo/calibrate.py finds it (don't move the car first), or --reset ends the test.")
    if calib is None:
        return check("camera mount", WARN, f"not calibrated: servo settings pan {settings[0]}, tilt {settings[1]} "
                     "taken as the true angles", "python3 demo/calibrate.py (car parked in the start box)")
    if (calib.get("pan_setting"), calib.get("tilt_setting")) != tuple(settings):
        return check("camera mount", WARN, f"calib.json is for pan {calib.get('pan_setting')}, tilt "
                     f"{calib.get('tilt_setting')}, the mat pose is now {settings[0]}, {settings[1]}: ignored",
                     "python3 demo/calibrate.py")
    return check("camera mount", PASS, f"calib.json from {calib.get('time', '?')}: pan {calib['pan_left_deg']:.1f} "
                 f"left, tilt {calib['tilt_down_deg']:.1f} down ({calib.get('rms_px', 0):.2f} px)")


def probe_calib():
    """Reads calib.json; only looks at the nudge file's time, never its contents."""
    import car_frame as cf
    nudge, calib_file = cf.NUDGE_FILE, cf.CALIB_FILE
    nudged = nudge.exists() and (not calib_file.exists() or nudge.stat().st_mtime > calib_file.stat().st_mtime)
    return calib_status(cf.load_calib(), (cf.PAN_SETTING, cf.TILT_SETTING), nudged)


def probe_clock():
    v = sh("timedatectl show -p NTPSynchronized --value")
    synced = {"yes": True, "no": False}.get(v)
    return clock_status(synced, time.localtime().tm_year)


def probe_i2c(use_imu):
    out = []
    try:
        from smbus2 import SMBus
    except ImportError:
        return [check("i2c bus", FAIL, "smbus2 not installed", "sudo apt install python3-smbus2")]
    try:
        bus = SMBus(1)
    except Exception as e:
        return [check("i2c bus", FAIL, f"can't open /dev/i2c-1: {e}", "Enable I2C: sudo raspi-config > Interface Options > I2C")]
    try:
        bus.read_byte(0x14)
        out.append(check("robot hat", PASS, "HAT MCU answers at 0x14"))
    except OSError:
        out.append(check("robot hat", FAIL, "no answer at 0x14", "Reseat the Robot HAT on the Pi's 40-pin header. Battery switch on?"))
    if use_imu:
        try:
            who = bus.read_byte_data(0x68, 0x75)          # WHO_AM_I, 0x68 on a real MPU-6050
            ok = who in IMU_IDS_OK
            out.append(check("imu wiring", PASS if ok else WARN, f"gyro at 0x68 (WHO_AM_I 0x{who:02x})",
                             "" if ok else "New chip ID: different IMU board? Run imu.py --check (turn direction) and --still 60 before driving."))
        except OSError:
            out.append(check("imu wiring", FAIL, "no device at 0x68",
                             "Check the 4 jumpers (VCC, GND, SDA, SCL) on the HAT's I2C header, then: i2cdetect -y 1"))
    bus.close()
    return out


def probe_imu_still():
    from imu import open_imu, collect
    ts, rates = collect(open_imu(), 2.0)
    d = np.degrees(rates)
    return imu_status(float(d.mean()), float(d.std()))


def probe_network():
    out = []
    ips = sh("hostname -I").split()
    active = [l.split(":")[0] for l in sh("nmcli -t -f NAME,TYPE connection show --active").splitlines()
              if ":802-11-wireless" in l or ":wifi" in l]
    if not ips:
        out.append(check("network", FAIL, "no IP address", "No Wi-Fi: turn the phone hotspot on, then power-cycle the car."))
    else:
        out.append(check("network", PASS, f"Wi-Fi {', '.join(active) or '?'}, IP {ips[0]} (Foxglove: ws://{ips[0]}:{FOX_PORT})"))
    s = socket.socket()
    try:
        s.bind(("0.0.0.0", FOX_PORT))
        out.append(check("foxglove port", PASS, f"{FOX_PORT} free"))
    except OSError:
        out.append(check("foxglove port", WARN, f"{FOX_PORT} already in use",
                         "Another stream script is still running: `pgrep -af python`, then kill it."))
    finally:
        s.close()
    return out


def probe_disk_git():
    out = []
    free_gb = shutil.disk_usage(REPO).free / 1e9
    st = FAIL if free_gb < 0.1 else WARN if free_gb < 0.5 else PASS
    out.append(check("disk", st, f"{free_gb:.1f} GB free", "Delete old demo/runs/ files or the backup images." if st != PASS else ""))
    rev = sh(f"git -C {REPO} rev-parse --short HEAD")
    dirty = sh(f"git -C {REPO} status --porcelain --untracked-files=no")
    if not rev:
        out.append(check("code version", WARN, "not a git checkout?", ""))
    elif dirty:
        out.append(check("code version", WARN, f"{rev} + local edits on the Pi",
                         "The Pi should run what's pushed: `git checkout .` then `git pull` (on the hotspot)."))
    else:
        out.append(check("code version", PASS, f"{rev}, clean"))
    return out


def probe_car():
    """Camera pose, camera fps/light/markers/check bar, ultrasonic. Moves servos, not wheels."""
    import cv2
    from picarx import Picarx
    from car_frame import load_mat, aim_camera
    from markers import make_detector, camera_matrix, measure
    from pi_see_markers import open_camera, SIDE_M, F_PX, SIZE

    out = []
    px = Picarx()
    px.stop()
    aim_camera(px)
    time.sleep(0.5)
    out.append(ultrasonic_status([px.get_distance() for _ in range(10)]))

    try:
        cam = open_camera()
    except Exception as e:
        return out + [check("camera", FAIL, f"won't open: {e}",
                            "Reseat the ribbon cable at both ends (contacts facing the right way), then reboot.")]
    det, K, mat = make_detector(), camera_matrix(F_PX, SIZE[0], SIZE[1]), load_mat()
    t0, frames, best = time.time(), [], []
    for _ in range(20):
        frames.append(cam.capture_array())
    fps = len(frames) / (time.time() - t0)
    cam.stop()
    out.append(fps_status(fps))
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames[-5:]]
    out.append(brightness_status(float(np.mean([g.mean() for g in grays]))))
    for g in grays:
        seen = [o for o in measure(g, det, K, SIDE_M) if o["id"] in mat["markers"]]   # load_mat: int IDs
        if len(seen) > len(best):
            best = seen
    ids = sorted(o["id"] for o in best)
    out.append(check("markers", PASS if len(ids) >= 2 else WARN, f"seen from here: {ids or 'none'}",
                     "" if len(ids) >= 2 else "Car in the start box? Camera at the mat pose? Mat flat, no glare?"))
    pairs = {}
    for i, a in enumerate(best):
        for b in best[i + 1:]:
            key = tuple(sorted([a["id"], b["id"]]))
            pairs[key] = float(np.linalg.norm([a["forward"] - b["forward"], a["left"] - b["left"], a["down"] - b["down"]]))
    out.append(spacing_status(pairs, mat["markers"]))
    return out


# ---- Runner ----------------------------------------------------------------------------------

def run_checks(quick=False, use_imu=True):
    """Run the checks, print and save the report. Returns True if nothing FAILed."""
    results = [probe_sudo(), probe_os(), *probe_modules(), *probe_power(), probe_clock(),
               *probe_i2c(use_imu), *probe_network(), *probe_disk_git(), probe_calib()]
    imu_ok = any(r["name"] == "imu wiring" and r["status"] != FAIL for r in results)
    if use_imu and imu_ok and not quick:
        try:
            results.append(probe_imu_still())
        except Exception as e:
            results.append(check("imu still test", FAIL, f"read failed: {e}", "Loose wire? Run: python3 demo/imu.py --check"))
    sudo_ok = results[0]["status"] == PASS
    if not quick and sudo_ok:
        try:
            results += probe_car()
        except Exception as e:
            results.append(check("car", FAIL, f"{type(e).__name__}: {e}", "Run the failing piece alone (pi_see_markers.py) to see the full error."))

    lines = [f"doctor {'--quick ' if quick else ''}{time.strftime('%Y-%m-%d %H:%M:%S')}"]
    for r in results:
        lines.append(f"{r['status']:4s}  {r['name']:16s} {r['msg']}")
        if r["fix"] and r["status"] != PASS:
            lines.append(f"{'':22s}-> {r['fix']}")
    n = {s: sum(r["status"] == s for r in results) for s in (PASS, WARN, FAIL)}
    lines.append(f"{n[PASS]} pass, {n[WARN]} warn, {n[FAIL]} fail")
    report = "\n".join(lines)
    print(report)
    try:
        RUNS.mkdir(exist_ok=True)
        (RUNS / time.strftime("doctor-%Y%m%d-%H%M%S.txt")).write_text(report + "\n")
    except OSError:
        pass
    return summarize(results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip camera, servos, ultrasonic and the gyro still test")
    ap.add_argument("--no-imu", action="store_true")
    args = ap.parse_args()
    sys.exit(0 if run_checks(quick=args.quick, use_imu=not args.no_imu) else 1)


if __name__ == "__main__":
    main()
