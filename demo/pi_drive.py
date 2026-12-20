"""Part 5: the car loop on the printed mat. Run over SSH on the car, from the repo root.

  python3 demo/pi_drive.py --speed-test 3   drive straight 3 s, then type the tape-measured distance
  python3 demo/pi_drive.py                  full run: drive, see markers, turn onto Larkin or stop
  python3 demo/pi_drive.py --mode stop      no turn: stop before the red line
  python3 demo/pi_drive.py --no-imu         heading from the steering angle only (Section 8 comparison)
  python3 demo/pi_drive.py --no-stream      skip Foxglove

Every run writes demo/runs/run-<time>.csv. Ctrl+C stops the motors at any time.

What happens each camera frame (the gyro runs on its own at ~100 Hz in a background thread):
  1. position predict: calibrated speed + IMU heading          (heading.predict_drive)
  2. markers -> car frame -> two-marker backsight for heading   (heading_from_two_markers)
  3. marker fixes -> position update                            (landmarks.fuse_markers)
  4. decide: keep driving, turn onto Larkin, or stop            (safety.safety_radius / must_stop)
"""
import argparse
import csv
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from car_frame import load_mat, to_car_frame, best_pair, PAN_SETTING, TILT_SETTING
from heading import HeadingTracker, heading_from_two_markers, predict_drive, wrap_angle
from landmarks import fuse_markers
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
P0_M = 0.02              # start-box placement doubt, 1 sigma
Q_POS = 0.02             # m per sqrt(s): speed error, wheel slip. Speed sd 0.007 m/s over ~3 s -> ~0.012; 0.02 adds margin [My read]
K_SIGMA = 3.0            # safety buffer = K_SIGMA x long-axis sigma
BACKSIGHT_DEG = 3.0      # two-marker heading noise, 1 sigma [My read: start here, tune]
MODEL_Q_DEG2_S = 4.0     # steering-model heading doubt growth (--no-imu) [My read]
CAL_S = 3.0              # gyro bias calibration, car still in the start box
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


def battery_volts():
    """Battery voltage from the Robot HAT: ADC A4 behind a 20k/10k divider, so x3 (SunFounder
    Robot HAT V4 docs). Speed per motor power drops as the battery drains. None if unreadable."""
    try:
        from robot_hat import ADC
        return round(ADC("A4").read_voltage() * 3, 2)
    except Exception:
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
    cam = open_camera()
    if fox:
        # The server only lives while this script runs, so connect Foxglove BEFORE the car drives.
        input("Connect Foxglove to ws://picarx.local:8765 now, then press Enter (car must sit still)...")
    head = make_heading(not args.no_imu, h0)
    det = make_detector()
    K = camera_matrix(F_PX, SIZE[0], SIZE[1])
    kf = KalmanFilter(mat["start"], np.eye(2) * P0_M ** 2)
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
                  "n_seen", "used", "backsight", "ultrasonic_cm"])

    phase, reason, h_turn0, t_turn0, frames = "straight", "", None, None, 0
    lane_y = mat["start"][1]                    # drive along the start line's y
    t0 = t_prev = time.time()
    px.set_dir_servo_angle(0)
    px.forward(POWER)
    try:
        while phase != "stopped":
            frame = cam.capture_array()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            now = time.time()
            dt, t_prev = now - t_prev, now
            frames += 1

            # 1. position predict from speed + heading
            if isinstance(head, ModelHeading):
                head.step(SPEED_MPS, dt)
            h, var = head.snapshot()
            predict_drive(kf, SPEED_MPS, SimpleNamespace(h=h, var=var), dt, Q_POS)

            # 2. markers in the car's frame; two in view = backsight for heading
            seen = [to_car_frame(o) for o in measure(gray, det, K, SIDE_M) if o["id"] in mm]
            pair, z = best_pair(seen), None
            if pair:
                a, b = pair
                z = heading_from_two_markers(a, b, mm[a["id"]], mm[b["id"]])
                head.backsight(z, np.radians(BACKSIGHT_DEG) ** 2)
                h, var = head.snapshot()

            # 3. position update from each marker
            sigma_angle = float(np.hypot(1.0, np.degrees(np.sqrt(var))))   # 1 deg bearing + heading doubt
            used = fuse_markers(kf, seen, mm, h, F_PX, SIDE_M, sigma_angle_deg=sigma_angle)

            # 4. decide
            buffer = safety_radius(kf.P, K_SIGMA)
            x_est, y_est = kf.x
            on_mat = -0.05 < x_est < mat["size"][0] + 0.05 and -0.05 < y_est < mat["size"][1] + 0.05
            dist = px.get_distance()
            if 0 < dist < ULTRASONIC_STOP_CM:
                phase, reason = "stopped", f"ultrasonic {dist:.0f} cm"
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
                   round(dist, 1)]
            log.writerow(row)
            print(f"\r{phase:8s} x {kf.x[0]:.2f} y {kf.x[1]:.2f}  buffer {buffer*100:4.1f} cm  "
                  f"heading {np.degrees(h):+6.1f}±{np.degrees(np.sqrt(var)):.1f}  markers {used}   ",
                  end="", flush=True)
            if fox:
                fox.log("/car", {"t": now, "phase": phase, "x": float(kf.x[0]), "y": float(kf.x[1]),
                                 "buffer_m": float(buffer), "heading_deg": float(np.degrees(h)),
                                 "heading_sigma_deg": float(np.degrees(np.sqrt(var))),
                                 "used": used, "n_seen": len(seen)})
    finally:
        px.stop()
        px.set_dir_servo_angle(0)
        cam.stop()
        head.stop()
        secs = max(1e-6, time.time() - t0)
        print(f"\nSTOP: {reason or 'Ctrl+C'}")
        print(f"estimate x {kf.x[0]:.3f} y {kf.x[1]:.3f} m   camera {frames / secs:.1f} Hz   "
              f"gyro {head.hz:.0f} Hz   log {log_path.name}")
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
    args = ap.parse_args()

    from picarx import Picarx
    px = Picarx()
    px.set_cam_pan_angle(PAN_SETTING)
    px.set_cam_tilt_angle(TILT_SETTING)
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
