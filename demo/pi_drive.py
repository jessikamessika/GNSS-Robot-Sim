"""Part 5: the car loop on the printed mat. Run over SSH on the car, from the repo root.

  python3 demo/pi_drive.py --speed-test 3   drive straight 3 s, then type the tape-measured distance
  python3 demo/pi_drive.py                  full run: drive, see markers, turn onto Larkin or stop
  python3 demo/pi_drive.py --mode stop      no turn: stop before the red line
  python3 demo/pi_drive.py --no-imu         heading from the steering angle only (Section 8 comparison)
  python3 demo/pi_drive.py --no-stream      skip Foxglove
  python3 demo/pi_drive.py --skip-doctor    skip the quick preflight (doctor.py --quick)
  python3 demo/pi_drive.py --no-start-check  drive even if the markers don't put the car in the start box
  python3 demo/pi_drive.py --mode stop --cover 1 2   Act 2 "tunnel": localize, then pause while you cover markers 1+2
  python3 demo/pi_drive.py --mode stop --spoof 1     Act 3: localize, then pause while you move marker 1
  python3 demo/pi_drive.py --mode stop --spoof 1 --no-gate   the same, but trusting every marker (the "before")
  python3 demo/pi_drive.py --mode stop --shutter-ms 0   camera exposure fully automatic (default: 8 ms at most)
  python3 demo/pi_drive.py --mode stop --save-frames    keep the camera images of the run, to see why a marker was missed
  python3 demo/pi_drive.py --mode stop --denoise off    camera noise reduction off (default on)

Every run writes demo/runs/run-<time>.csv. Ctrl+C stops the motors at any time.

Safe stops added Dec 20 (deployment work): a watchdog thread cuts the motors if the loop
stops coming round (camera hung), the loop stops if the gyro goes stale (loose IMU wire),
and each CSV row logs loop_ms, imu_age_ms and cpu_c so a stop can be explained afterwards.

What happens each camera frame (the gyro runs on its own at ~100 Hz in a background thread):
  1. position predict: calibrated speed + IMU heading          (heading.predict_drive)
  2. markers -> car frame -> drop any that moved                (gate.MarkerGate)
     -> two-marker backsight for heading                        (heading_from_two_markers)
  3. trusted marker fixes -> position update                    (landmarks.fuse_markers)
  4. decide: keep driving, turn onto Larkin, or stop            (safety.safety_radius / must_stop)
"""
import argparse
import csv
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from car_frame import load_mat, to_car_frame, best_pair, aim_camera, camera_mount
from gate import MarkerGate, spacing_error, SPACING_TOL_M
from heading import HeadingTracker, heading_from_two_markers, predict_drive, wrap_angle
from landmarks import fuse_markers, landmark_fix
from live_view import LiveView
from markers import make_detector, camera_matrix, measure
from pi_see_markers import open_camera, SIDE_M, F_PX, SIZE
from safety import safety_radius, must_stop

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.sim.kalman import KalmanFilter  # noqa: E402

# ---- Settings to tune on your car (all [Unverified] until you measure them) ----------------
POWER = 20               # motor power 0-100 for px.forward()
CAL_VOLTS = None         # battery voltage during the speed test. Set it (e.g. 8.05) to scale speed by battery
SPEED_MPS = 0.25813      # --speed-test mean at POWER (Dec 19: 0.270/0.257/0.255/0.253/0.255, sd 0.007 = 2.7%)
STEER_RIGHT_DEG = 30     # full right lock for px.set_dir_servo_angle (SunFounder: + = right)
TURN_RADIUS_M = 0.28     # camera's circle at full right lock (Jess, Dec 19: 57.0 / 56.8 / 55.5 cm diameters)
TURN_X = 0.97            # start the turn here (camera x) = 1.355 - TURN_RADIUS_M - 0.10
TURN_DEG = 75            # stop turning after this much heading change (the gyro measures it)
TURN_MAX_S = 3.0         # ...or after this long, whichever comes first
ULTRASONIC_STOP_CM = 15  # hard backup stop
HOLD_GAIN = 2.0          # lane hold: degrees of steering per degree of heading error [My read: tune]
LANE_GAIN = 1.5          # lane hold: radians of heading correction per metre off the lane line
HOLD_MAX_DEG = 15        # lane hold never steers harder than this
LANE_SHIFT_MAX_M = 0.04  # lane line may follow the parked car this far off mat "start" y, so the route still meets the red zone
P0_M = 0.02              # start-box placement doubt, 1 sigma
Q_POS = 0.02             # m per sqrt(s): speed error, wheel slip. Speed sd 0.007 m/s over ~3 s -> ~0.012; 0.02 adds margin [My read]
K_SIGMA = 3.0            # safety buffer = K_SIGMA x long-axis sigma
BACKSIGHT_DEG = 3.0      # two-marker heading noise, 1 sigma [My read: start here, tune]
MODEL_Q_DEG2_S = 4.0     # steering-model heading doubt growth (--no-imu) [My read]
CAL_S = 3.0              # gyro bias calibration, car still in the start box
LOOP_TIMEOUT_S = 0.5     # watchdog: no loop pass for this long = motors off (normal pass ~0.05 s, worst seen 0.084)
IMU_STALE_S = 0.25       # gyro silent this long = heading can't be trusted = stop (normal ~0.01 s)
START_CHECK_S = 1.0      # start check: look this long before the motors turn on (Dec 22: "localize before you move")
START_POS_M = 0.10       # ...markers must put the camera within this of mat.json "start" [My read: tune]
START_HEADING_DEG = 15   # ...and the car within this of "start_heading_deg" [My read: tune]
SHUTTER_MS = 8           # longest camera exposure. Dec 26, dim room, 2 runs each: 63 marker sightings at 8 ms, 14 at 30 ms (automatic)
MAX_SAVED_FRAMES = 150   # --save-frames: kept in memory until the car has stopped (about 190 MB, 5 s at 30 Hz)
SLOW_LOOP_MS = 200       # count loop passes slower than this (each one = 5 cm driven blind at 0.26 m/s)
FAINT_THRESH_C = 3       # second look, fainter edges: adaptiveThreshConstant (OpenCV default 7)
FAINT_OTSU_SD = 2.0      # ...and minOtsuStdDev (OpenCV default 5.0). Dec 30: markers missed while driving in dim light
LAST_START_CHECK = Path(__file__).parent / "last_start_check.jpg"   # a refused start check's best frame (not in git)
COAST_S = 1.0            # after the stop command: keep reading the ultrasonic this long (how far does it roll on?)
# --------------------------------------------------------------------------------------------


class ModelHeading:
    """--no-imu: heading from the steering angle (measured turning circle). Same interface as HeadingThread."""

    def __init__(self, h0):
        self.h, self.var, self.steer_deg, self.hz = h0, np.radians(1.0) ** 2, 0.0, 0.0

    def step(self, speed, dt):
        # circle model: at full lock the camera drives a circle of TURN_RADIUS_M, so yaw rate = v / R.
        # Right steer (+) turns clockwise (heading goes down). Straight = no turn.
        if self.steer_deg:
            self.h = float(wrap_angle(self.h - np.sign(self.steer_deg) * speed / TURN_RADIUS_M * dt))
        self.var += np.radians(1.0) ** 2 * MODEL_Q_DEG2_S * dt

    def snapshot(self):
        return self.h, self.var

    def backsight(self, z, r_var):
        pass                      # steering-only baseline: no marker heading, for a fair comparison

    def stop(self):
        pass


class Watchdog(threading.Thread):
    """Cuts the motors if the drive loop stops calling kick() for LOOP_TIMEOUT_S.

    Why a separate thread: if cam.capture_array() hangs (camera cable, driver), the loop is
    stuck inside it and can't stop the car itself. This thread still runs and can.
    """

    def __init__(self, px, timeout=LOOP_TIMEOUT_S):
        super().__init__(daemon=True)
        self.px, self.timeout = px, timeout
        self.last = time.time()
        self.tripped = ""          # reason, once it has fired
        self.armed = True

    def kick(self):
        self.last = time.time()

    def run(self):
        while self.armed and not self.tripped:
            late = time.time() - self.last
            if late > self.timeout:
                self.px.stop()
                self.tripped = f"watchdog: no loop pass for {late:.2f} s (camera hung?)"
                print(f"\n{self.tripped}. Motors OFF. Ctrl+C if the script doesn't exit.", flush=True)
            time.sleep(0.02)

    def disarm(self):
        self.armed = False


def cpu_temp_c():
    """CPU temperature, degrees C, from the kernel (cheap enough for every loop pass)."""
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except (OSError, ValueError):
        return None


def make_heading(use_imu, h0):
    if not use_imu:
        return ModelHeading(h0)
    from imu import open_imu, collect, HeadingThread
    imu = open_imu()
    tracker = HeadingTracker(heading0=h0)
    print(f"Calibrating gyro bias: keep the car STILL for {CAL_S:.0f} s...")
    tracker.calibrate_bias(collect(imu, CAL_S)[1])
    print(f"  bias {np.degrees(tracker.bias):+.3f} deg/s")
    th = HeadingThread(imu, tracker)
    th.start()
    return th


def lane_line(start_y, mat_y):
    """The y the lane hold drives along: where the car was really parked, so it doesn't steer sideways at once.

    Dec 31: parked 2 cm right of the mat's start line, every drive swung about 5 deg left at the start.
    Kept within LANE_SHIFT_MAX_M of the mat's line: further off, a straight drive could pass beside the red zone."""
    return float(np.clip(start_y, mat_y - LANE_SHIFT_MAX_M, mat_y + LANE_SHIFT_MAX_M))


def check_start_pose(seen, mm, start_xy, h0, pos_tol=None, heading_tol_deg=None):
    """Do the markers in view put the car in the start box, facing along the mat? -> (ok, message).

    seen: one frame's observations in the car frame (to_car_frame), known IDs only.
    Two markers give the heading (backsight); each marker then gives a position fix (resection).
    Without this check the car trusts mat.json's start pose blindly: off the mat or facing
    backwards it would still "drive the route" in its head (found Dec 22).
    """
    pos_tol = START_POS_M if pos_tol is None else pos_tol
    heading_tol_deg = START_HEADING_DEG if heading_tol_deg is None else heading_tol_deg
    ids = sorted(o["id"] for o in seen or [])
    if len(ids) < 2:
        return False, (f"NOT LOCALIZED: sees markers {ids or 'none'}, needs 2. Car in the start box, "
                       "facing along the mat? Camera at the mat pose? Mat flat, no glare?")
    if len(set(ids)) < len(ids):
        return False, f"MARKERS DISAGREE: sees {ids}, the same marker twice. One is a copy: take it away."
    a, b = best_pair(seen)
    if spacing_error(a, b, mm) > SPACING_TOL_M:
        got = np.hypot(a["forward"] - b["forward"], a["left"] - b["left"])
        want = np.linalg.norm(np.subtract(mm[a["id"]], mm[b["id"]]))
        return False, (f"MARKERS DISAGREE: {a['id']} and {b['id']} are {got*100:.0f} cm apart, the map says "
                       f"{want*100:.0f} cm. One has been moved. Put it back.")
    h, pos = start_fix(seen, mm)
    dh = float(np.degrees(wrap_angle(h - h0)))
    if abs(dh) > heading_tol_deg:
        return False, (f"NOT LOCALIZED: markers {ids} say the car points {dh:+.0f} deg off the mat direction "
                       f"(limit {heading_tol_deg:.0f}). Straighten it in the start box.")
    off = float(np.linalg.norm(pos - np.asarray(start_xy, float)))
    if off > pos_tol:
        return False, (f"NOT LOCALIZED: markers {ids} put the car {off*100:.0f} cm from the start box "
                       f"(limit {pos_tol*100:.0f} cm) at x {pos[0]:.2f} y {pos[1]:.2f}. Move it into the box.")
    return True, f"localized: markers {ids}, {off*100:.1f} cm from start, heading {dh:+.1f} deg"


def start_fix(seen, mm):
    """One still frame with 2+ mat markers -> (heading from the longest backsight, mean camera position)."""
    a, b = best_pair(seen)
    h = float(heading_from_two_markers(a, b, mm[a["id"]], mm[b["id"]]))
    return h, np.mean([landmark_fix(o, mm[o["id"]], h) for o in seen], axis=0)


def start_check(cam, det, K, mm, start_xy, h0, seconds=None, view=None, faint_det=None):
    """Look for START_CHECK_S and judge the frame with the most known markers.

    A frame where the normal detector finds fewer than 2 mat markers gets a second look with fainter edges
    (Dec 30: at 8 ms in dim light the check saw 1 marker), and keeps whichever look found more. The rules
    in check_start_pose stay the same. Refused: the best frame goes to LAST_START_CHECK, to look at.

    Returns (ok, message, start position). The start position is the camera position averaged over every
    frame that sees 2+ mat markers and passes check_start_pose on its own (a crooked or odd frame can't
    pull it). None when refused. Dec 30: the filter started at mat["start"], wherever the car really sat."""
    seconds = START_CHECK_S if seconds is None else seconds
    faint_det = make_faint_detector() if faint_det is None else faint_det
    best, best_frame, best_faint, t_end = [], None, False, time.time() + seconds
    fixes = []                                   # camera position from each good still frame
    while time.time() < t_end:
        frame = cam.capture_array()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        seen = [to_car_frame(o) for o in measure(gray, det, K, SIDE_M) if o["id"] in mm]
        faint = False
        if len(seen) < 2:
            more = [to_car_frame(o) for o in measure(gray, faint_det, K, SIDE_M) if o["id"] in mm]
            if len(more) > len(seen):
                seen, faint = more, True
        if view:
            view.offer(frame, seen, phase="start check")
        if best_frame is None or len(seen) > len(best):
            best, best_frame, best_faint = seen, frame, faint
        if len(seen) >= 2 and check_start_pose(seen, mm, start_xy, h0)[0]:
            fixes.append(start_fix(seen, mm)[1])
    ok, msg = check_start_pose(best, mm, start_xy, h0)
    if ok and best_faint:
        msg += " (faint-edge look)"
    start = None
    if ok:
        start = np.mean(fixes, axis=0)
        spread = np.std(fixes, axis=0) * 100
        msg += (f"; filter starts at x {start[0]:.3f} y {start[1]:.3f}, the mean of {len(fixes)} frames "
                f"(sd {spread[0]:.1f}/{spread[1]:.1f} cm)")
    if not ok and best_frame is not None:
        cv2.imwrite(str(LAST_START_CHECK), best_frame)
        print(f"start check refused: its best frame ({len(best)} mat marker(s)) saved to {LAST_START_CHECK}")
    return ok, msg, start


def grab(cam):
    """One camera image and its SensorTimestamp (ns; picamera2: start of the exposure, on the same clock as
    time.monotonic_ns). Same image as capture_array(). A camera without capture_request (the tests'): no stamp."""
    if not hasattr(cam, "capture_request"):
        return cam.capture_array(), None
    req = cam.capture_request()
    try:
        return req.make_array("main"), req.get_metadata().get("SensorTimestamp")
    finally:
        req.release()


def image_age_ms(stamp):
    """How old an image is now, ms (None without a timestamp). Includes the exposure itself."""
    return None if stamp is None else (time.monotonic_ns() - stamp) / 1e6


def log_after_stop(px, path, t_stop, seconds=None):
    """Logging only: read the ultrasonic for COAST_S after the stop command, to see how far the car rolls on.
    Returns the readings [(seconds since the stop, cm)]; -1/-2 = no echo."""
    seconds = COAST_S if seconds is None else seconds
    out = []
    try:
        while (t := time.time() - t_stop) < seconds:
            out.append((round(t, 3), round(float(px.get_distance()), 1)))
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_since_stop_s", "ultrasonic_cm"])
        w.writerows(out)
    return out


def exposure_line(cam, denoise=True):
    """Exposure time and gain the camera is using right now. Only call it while the car is still: it waits
    for a frame."""
    md = cam.capture_metadata()
    ms = md["ExposureTime"] / 1000
    return (f"camera: exposure {ms:.1f} ms, gain {md['AnalogueGain']:.1f} (the car moves {ms * SPEED_MPS:.1f} mm "
            f"per exposure), denoise {'on' if denoise else 'off'}")


def make_faint_detector():
    """The second look (driving loop: no mat marker found; start check: fewer than 2): accepts fainter edges
    (lower threshold) and flatter-looking cells (lower Otsu spread). More false squares, so the mat-ID
    filter and the gate still apply."""
    det = make_detector()
    p = det.getDetectorParameters()
    p.adaptiveThreshConstant = FAINT_THRESH_C
    p.minOtsuStdDev = FAINT_OTSU_SD
    det.setDetectorParameters(p)
    return det


def save_frames(folder, frames):
    """frames: [(estimated x, gray image, marker IDs seen)] -> one JPEG each, named by order, x and IDs."""
    folder.mkdir()
    for n, (x, gray, ids) in enumerate(frames):
        cv2.imwrite(str(folder / f"{n:03d}_x{x*100:.0f}cm_ids-{'-'.join(map(str, ids)) or 'none'}.jpg"), gray)
    print(f"saved {len(frames)} camera images to {folder.name}")


def battery_volts():
    """Battery voltage from the Robot HAT: ADC A4 behind a 20k/10k divider, so x3 (SunFounder
    Robot HAT V4 docs). Speed per motor power drops as the battery drains. None if unreadable.

    Dec 27: right after Picarx(), which restarts the HAT's chip, it read 11.19 V. The most it can really
    read is 3.3 x 3 = 9.9 V, so anything above that is a bad read: wait a moment and ask again."""
    try:
        from robot_hat import ADC
        for _ in range(5):
            v = round(ADC("A4").read_voltage() * 3, 2)
            if v <= 9.9:
                return v
            time.sleep(0.2)
    except Exception:
        pass
    return None


def open_stream(enabled):
    if not enabled:
        return None
    try:
        import foxglove
    except ImportError:
        print("foxglove not installed: streaming off")
        return None
    foxglove.start_server(name="picar-x", host="0.0.0.0", port=8765)
    print("Foxglove: ws://<pi-address>:8765, topic /car")
    return foxglove


def speed_test(px, seconds):
    print(f"battery {battery_volts()} V")
    input(f"Car in the start box, path clear. Press Enter to drive {seconds:.1f} s at power {POWER}...")
    px.set_dir_servo_angle(0)
    px.forward(POWER)
    time.sleep(seconds)
    px.stop()
    d = float(input("Tape-measure how far the front wheels moved, in metres (e.g. 0.62): "))
    print(f"speed = {d / seconds:.3f} m/s at power {POWER}. Repeat 5x, put the mean in SPEED_MPS.")


def run(px, args):
    mat = load_mat()
    mm = mat["markers"]
    h0 = np.radians(mat["start_heading_deg"])
    fox = open_stream(not args.no_stream)
    denoise = getattr(args, "denoise", "on") == "on"
    cam = open_camera(max_shutter_ms=getattr(args, "shutter_ms", SHUTTER_MS), denoise=denoise)
    if hasattr(cam, "capture_metadata"):         # the tests' fake cameras don't have it
        print(exposure_line(cam, denoise))
    det = make_detector()
    faint_det = make_faint_detector()
    K = camera_matrix(F_PX, SIZE[0], SIZE[1])
    pan, tilt, source = camera_mount()
    print(f"camera mount: pan {pan:.1f} deg left, tilt {tilt:.1f} deg down, from {source}")
    view = LiveView(mat=mat)                     # for the phone page. Off when run over SSH
    start_xy = mat["start"]                      # --no-start-check: trust mat.json, as before
    if not args.no_start_check:
        # Localize before you move: before the gyro calibration and Foxglove wait, so a bad start fails fast.
        ok, msg, start_xy = start_check(cam, det, K, mm, mat["start"], h0, view=view, faint_det=faint_det)
        print(msg)
        if not ok:
            cam.stop()
            view.close(phase="not driving", reason=msg)
            print("Not driving. Fix the line above (or --no-start-check if you know why).")
            return
    covered = set(getattr(args, "cover", None) or [])
    if covered:
        # Act 2 ("tunnel", Dec 23): localize on the markers first, THEN lose them, like GNSS
        # dropping at a tunnel entrance. The start check needs markers 0 + 1, so cover after it.
        input(f"Localized. Cover marker(s) {sorted(covered)} with paper now (don't bump the car), "
              "then press Enter...")
    spoofed = set(getattr(args, "spoof", None) or [])
    if spoofed:
        # Act 3: the start check would catch a marker moved before this point, so move it after.
        input(f"Localized. Move marker(s) {sorted(spoofed)} now (cover the printed one, don't bump the car), "
              "then press Enter...")
    if fox:
        # The server only lives while this script runs, so connect Foxglove BEFORE the car drives.
        input("Connect Foxglove to ws://picarx.local:8765 now, then press Enter (car must sit still)...")
    head = make_heading(not args.no_imu, h0)
    kf = KalmanFilter(start_xy, np.eye(2) * P0_M ** 2)
    gate = MarkerGate(mm, F_PX, SIDE_M, enabled=not getattr(args, "no_gate", False))
    if not gate.enabled:
        print("NO GATE: every marker is trusted, even a moved one.")
    zone = mat["red_zone"]                      # the printed red polygon (Larkin turn passes south of it)
    turn_half_width = (mat["turn_zone_x"][1] - mat["turn_zone_x"][0]) / 2
    v = battery_volts()
    print(f"battery {v} V" + ("   LOW: charge it, speed calibration won't hold" if v and v < 7.15 else ""))
    global SPEED_MPS
    if CAL_VOLTS and v:
        # Motor speed ~ proportional to the voltage it gets (same PWM power, lower battery = slower).
        SPEED_MPS = SPEED_MPS * v / CAL_VOLTS
        print(f"speed scaled for battery: {SPEED_MPS:.3f} m/s ({v} V vs {CAL_VOLTS} V at calibration)")
    if SPEED_MPS == 0.20:
        print("NOTE: SPEED_MPS is still the 0.20 placeholder. Run --speed-test first.")

    runs = Path(__file__).parent / "runs"
    runs.mkdir(exist_ok=True)
    log_path = runs / time.strftime("run-%Y%m%d-%H%M%S.csv")
    log = csv.writer(open(log_path, "w", newline=""))
    log.writerow(["t", "phase", "x", "y", "buffer_m", "heading_deg", "heading_sigma_deg",
                  "n_seen", "used", "backsight", "ultrasonic_cm", "loop_ms", "imu_age_ms", "cpu_c", "nis", "rejected", "img_age_ms"])

    phase, reason, h_turn0, t_turn0, frames = "straight", "", None, None, 0
    lane_y = lane_line(start_xy[1], mat["start"][1])   # drive straight on from where the car was parked
    sonar_ok = sonar_n = slow = 0
    spoof_seen = spoof_used = 0                 # Act 3: how often was the moved marker seen, and trusted?
    sightings = dict.fromkeys(sorted(mm), 0)     # frames in which each marker was seen
    faint_sightings = dict.fromkeys(sorted(mm), 0)   # ...only by the second, fainter-edge look
    kept = [] if getattr(args, "save_frames", False) else None
    covered_seen, last_fix_x = 0, None          # Act 2: did a covered marker leak through? where was the last fix?
    loop_ms_max = 0.0
    wd = Watchdog(px)
    t0 = t_prev = last_now = time.time()
    px.set_dir_servo_angle(0)
    px.forward(POWER)
    wd.start()
    try:
        while phase != "stopped":
            frame, stamp = grab(cam)
            wd.kick()
            if wd.tripped:                       # motors already off; don't predict motion we didn't make
                reason = wd.tripped
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            now = time.time()
            dt, t_prev = now - t_prev, now
            last_now = now                       # the time the filter's position is for (logging only)
            frames += 1
            loop_ms = dt * 1000
            loop_ms_max = max(loop_ms_max, loop_ms) if frames > 1 else 0.0   # 1st pass includes start-up
            slow += frames > 1 and loop_ms > SLOW_LOOP_MS
            imu_age = head.age() if hasattr(head, "age") else 0.0

            # 1. position predict from speed + heading
            if isinstance(head, ModelHeading):
                head.step(SPEED_MPS, dt)
            h, var = head.snapshot()
            predict_drive(kf, SPEED_MPS, SimpleNamespace(h=h, var=var), dt, Q_POS)

            # 2. markers in the car's frame; two in view = backsight for heading
            seen = [to_car_frame(o) for o in measure(gray, det, K, SIDE_M) if o["id"] in mm]
            for i in {o["id"] for o in seen}:
                sightings[i] += 1
            if not seen:                         # nothing: look again at the same image, fainter edges allowed
                seen = [dict(to_car_frame(o), faint=True)          # faint: fix_noise uses SIGMA_PX_FAINT
                        for o in measure(gray, faint_det, K, SIDE_M) if o["id"] in mm]
                for i in {o["id"] for o in seen}:
                    faint_sightings[i] += 1
            if kept is not None and len(kept) < MAX_SAVED_FRAMES:
                kept.append((float(kf.x[0]), gray, sorted(o["id"] for o in seen)))
            #    but first the gate: a moved marker must not touch the heading or the position
            sigma_angle = float(np.hypot(1.0, np.degrees(np.sqrt(var))))   # 1 deg bearing + heading doubt
            trusted, news = gate.screen(kf, seen, h, sigma_angle)
            for msg in news:
                print(f"\n{msg}", flush=True)
            pair, z = best_pair(trusted), None
            if pair:
                a, b = pair
                z = heading_from_two_markers(a, b, mm[a["id"]], mm[b["id"]])
                r_var = np.radians(BACKSIGHT_DEG) ** 2
                if gate.backsight_ok(z, h, var, r_var):
                    head.backsight(z, r_var)
                    h, var = head.snapshot()

            # 3. position update from each trusted marker
            sigma_angle = float(np.hypot(1.0, np.degrees(np.sqrt(var))))   # 1 deg bearing + heading doubt
            img_age = image_age_ms(stamp)            # how old this image is as its markers go into the filter
            used = fuse_markers(kf, trusted, mm, h, F_PX, SIDE_M, sigma_angle_deg=sigma_angle)
            covered_seen += sum(o["id"] in covered for o in seen)
            spoof_seen += sum(o["id"] in spoofed for o in seen)
            spoof_used += sum(i in spoofed for i in used)
            if used:
                last_fix_x = float(kf.x[0])

            # 4. decide
            buffer = safety_radius(kf.P, K_SIGMA)
            x_est, y_est = kf.x
            on_mat = -0.05 < x_est < mat["size"][0] + 0.05 and -0.05 < y_est < mat["size"][1] + 0.05
            dist = px.get_distance()
            sonar_n += 1
            sonar_ok += dist > 0                     # -1/-2 = no echo, not a distance
            if wd.tripped:
                phase, reason = "stopped", wd.tripped
            elif imu_age > IMU_STALE_S:
                phase, reason = "stopped", f"imu stale: no gyro reading for {imu_age*1000:.0f} ms ({head.error or 'no error text'})"
            elif 0 < dist < ULTRASONIC_STOP_CM:
                phase, reason = "stopped", f"ultrasonic {dist:.0f} cm"
            elif len(gate.distrusted) >= 2:
                # one odd marker = the marker moved. Two = maybe it's the car that's wrong.
                phase, reason = "stopped", (f"markers {sorted(gate.distrusted)} both disagree with the car: "
                                            "can't tell which is wrong")
            elif not on_mat:
                phase, reason = "stopped", "estimate left the mat"
            elif must_stop(kf.x, kf.P, zone, K_SIGMA)[0]:
                phase, reason = "stopped", "buffer touches the red zone"
            elif phase == "straight" and args.mode == "turn" and kf.x[0] >= TURN_X:
                if buffer < turn_half_width:
                    phase, h_turn0, t_turn0 = "turning", h, now
                    px.set_dir_servo_angle(STEER_RIGHT_DEG)
                    if isinstance(head, ModelHeading):
                        head.steer_deg = STEER_RIGHT_DEG
                else:
                    phase, reason = "stopped", f"UNSURE at the turn: buffer {buffer*100:.0f} cm > {turn_half_width*100:.0f} cm"
            elif phase == "turning":
                turned = -np.degrees(wrap_angle(h - h_turn0))          # right turn = heading goes down
                if turned >= TURN_DEG or now - t_turn0 > TURN_MAX_S:
                    phase, reason = "stopped", f"turned {turned:.0f} deg onto Larkin"

            # 5. lane hold (gyro only): steer back toward the lane line, so a car that pulls
            #    right still drives straight down Broadway. --no-imu keeps the wheels straight.
            if phase == "straight" and not isinstance(head, ModelHeading):
                want = np.clip(LANE_GAIN * (lane_y - y_est), -np.radians(10), np.radians(10))
                err_deg = float(np.degrees(wrap_angle(want - h)))         # + = need to turn left
                steer = float(np.clip(-HOLD_GAIN * err_deg, -HOLD_MAX_DEG, HOLD_MAX_DEG))
                px.set_dir_servo_angle(steer)

            row = [round(now - t0, 3), phase, round(kf.x[0], 4), round(kf.x[1], 4), round(buffer, 4),
                   round(float(np.degrees(h)), 2), round(float(np.degrees(np.sqrt(var))), 2),
                   len(seen), " ".join(map(str, used)), "" if z is None else round(float(np.degrees(z)), 2),
                   round(dist, 1), round(loop_ms, 1), round(imu_age * 1000, 1), cpu_temp_c(),
                   " ".join(f"{i}:{n:.1f}" for i, n in gate.last_nis.items()),
                   " ".join(map(str, sorted(gate.distrusted))), "" if img_age is None else round(img_age, 1)]
            log.writerow(row)
            view.offer(frame, seen, gate.distrusted, kf, h, phase=phase, off_m=round(buffer, 3))
            print(f"\r{phase:8s} x {kf.x[0]:.2f} y {kf.x[1]:.2f}  buffer {buffer*100:4.1f} cm  "
                  f"heading {np.degrees(h):+6.1f}±{np.degrees(np.sqrt(var)):.1f}  markers {used}   ",
                  end="", flush=True)
            if fox:
                fox.log("/car", {"t": now, "phase": phase, "x": float(kf.x[0]), "y": float(kf.x[1]),
                                 "buffer_m": float(buffer), "heading_deg": float(np.degrees(h)),
                                 "heading_sigma_deg": float(np.degrees(np.sqrt(var))),
                                 "used": used, "n_seen": len(seen), "rejected": sorted(gate.distrusted)})
    finally:
        wd.disarm()
        t_stop = time.time()
        px.stop()
        px.set_dir_servo_angle(0)
        coast = log_after_stop(px, log_path.with_name(log_path.stem + "-after-stop.csv"), t_stop)
        cam.stop()
        head.stop()
        view.close(phase="stopped", reason=reason or "Ctrl+C")
        secs = max(1e-6, time.time() - t0)
        print(f"\nSTOP: {reason or 'Ctrl+C'}")
        print(f"estimate x {kf.x[0]:.3f} y {kf.x[1]:.3f} m   camera {frames / secs:.1f} Hz   "
              f"gyro {head.hz:.0f} Hz   log {log_path.name}")
        print(f"health: slowest loop {loop_ms_max:.0f} ms, {slow} passes over {SLOW_LOOP_MS} ms, "
              f"ultrasonic echoes {sonar_ok}/{sonar_n}, CPU {cpu_temp_c()} C")
        echoes = [cm for _, cm in coast if cm > 0]
        print(f"after the stop: command sent {(t_stop - last_now) * 1000:.0f} ms after the last frame's time "
              f"({(t_stop - last_now) * SPEED_MPS * 100:.1f} cm at SPEED_MPS); {len(coast)} ultrasonic readings in "
              f"{COAST_S:.0f} s, " + (f"{echoes[0]:.1f} -> {echoes[-1]:.1f} cm" if echoes else "no echo"))
        print(f"markers seen, in {frames} frames: " + ", ".join(f"ID {i} x{n}" for i, n in sightings.items())
              + "   + fainter edges: " + ", ".join(f"ID {i} x{n}" for i, n in faint_sightings.items()))
        if kept:
            save_frames(log_path.with_name(log_path.stem + "-frames"), kept)
        if last_fix_x is not None:
            print(f"last marker fix at x {last_fix_x:.2f} m, then {kf.x[0] - last_fix_x:.2f} m blind (estimate)")
        if covered:
            print(f"covered {sorted(covered)}: seen {covered_seen} times"
                  + ("  -> paper slipped or too thin: DON'T COUNT this run" if covered_seen else "  (good)"))
        for i, why in sorted(gate.distrusted.items()):
            print(f"rejected marker {i}: {why}")
        if spoofed:
            print(f"moved {sorted(spoofed)}: seen {spoof_seen} times, trusted {spoof_used} times"
                  + ("  -> never seen: DON'T COUNT this run" if not spoof_seen else ""))
        if fox:
            try:
                input("Foxglove still connected: look at the plots, then press Enter to close the stream...")
            except (KeyboardInterrupt, EOFError):
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed-test", type=float, metavar="SECONDS")
    ap.add_argument("--mode", choices=["turn", "stop"], default="turn")
    ap.add_argument("--no-imu", action="store_true")
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--skip-doctor", action="store_true")
    ap.add_argument("--no-start-check", action="store_true", help="drive even if not localized in the start box")
    ap.add_argument("--cover", type=int, nargs="+", metavar="ID",
                    help="Act 2: after the start check, pause so you can cover these marker IDs")
    ap.add_argument("--spoof", type=int, nargs="+", metavar="ID",
                    help="Act 3: after the start check, pause so you can move these marker IDs")
    ap.add_argument("--no-gate", action="store_true",
                    help="trust every marker, even a moved one (Act 3 comparison; also for wheels-up tests)")
    ap.add_argument("--shutter-ms", type=float, metavar="MS", default=SHUTTER_MS,
                    help=f"longest camera exposure allowed (default {SHUTTER_MS}; 0 = automatic)")
    ap.add_argument("--save-frames", action="store_true",
                    help="save the run's camera images to demo/runs/run-<time>-frames/")
    ap.add_argument("--denoise", choices=["on", "off"], default="on",
                    help="camera noise reduction (default on)")
    args = ap.parse_args()

    if not args.skip_doctor:
        # Before Picarx(): that's where the sudo prompt that freezes SSH would appear.
        from doctor import run_checks
        if not run_checks(quick=True, use_imu=not args.no_imu):
            sys.exit("Preflight FAILED: fix the lines above (or --skip-doctor if you know why).")

    from picarx import Picarx
    px = Picarx()
    aim_camera(px)
    try:
        if args.speed_test:
            speed_test(px, args.speed_test)
        else:
            run(px, args)
    except KeyboardInterrupt:
        pass
    finally:
        px.stop()


if __name__ == "__main__":
    main()
