"""Follow me: the car follows a person holding a marker card. No mat needed. Run on the car.

  python3 demo/follow_me.py             follow card ID 7 for up to 60 s
  python3 demo/follow_me.py --id 5      another card (use 3-7: IDs 0-2 are printed on the mat)
  python3 demo/follow_me.py --dry-run   motors never turn on: prints what it would do

The card is one 7.0 cm marker from marker_sheet.pdf. Hold it facing the car, 0.5 to 1 m ahead of it
and 5 to 20 cm higher than the camera (lower or higher, it leaves the picture when the car gets close).
Walk slowly: the car does about 0.26 m/s.

Each camera frame:
  1. measure the card: distance and bearing, like one distance-and-angle shot to a prism
     (not found? look again at half size with a more sensitive setting, for dim or backlit cards)
  2. steer toward its bearing
  3. drive if it is farther than GO_M, wait if it is nearer than STOP_M. It never reverses (no rear sensor).

When it loses the card it saves that image in demo/runs/run-follow-<time>-frames/, to see why.

It stops and waits when the card is out of sight, or when something is closer than the ultrasonic
limit. It quits after MAX_RUN_S, after LOST_QUIT_S without the card, on Ctrl+C, or if the camera
hangs (same watchdog as pi_drive.py). It keeps no map and no position: this is tracking, not localization.
"""
import argparse
import csv
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from car_frame import to_car_frame
from live_view import LiveView
from markers import DICT, make_detector, camera_matrix, measure
from pi_drive import Watchdog, POWER, ULTRASONIC_STOP_CM, battery_volts, exposure_line
from pi_see_markers import open_camera, SIDE_M, F_PX, SIZE

CARD_ID = 7
PAN, TILT = 0, 15        # camera straight ahead, 15 deg UP (Jess's car: tilt negative = down) [tune on the car]
STOP_M = 0.40            # card nearer than this: wait
GO_M = 0.50              # card farther than this: drive. The gap stops it from twitching at one distance
MAX_CARD_M = 2.0         # ignore a card farther than this
STEER_GAIN = 1.0         # degrees of steering per degree of bearing [tune on the car]
STEER_MAX_DEG = 30       # full lock, same as pi_drive.py
LOST_S = 0.5             # card unseen this long: motors off (Dec 26, 1 run: rolled 24 cm after the card was hidden)
SEEN_FRAMES = 3          # card must be seen this many times...
SEEN_S = 0.5             # ...within this long before the car moves
MAX_LOST_IMAGES = 20     # images kept (in memory until the car has stopped) of the moments it lost the card
SHUTTER_MS = 4           # longest camera exposure. Half of pi_drive.py's 8: a hand-held card smears more than the mat
LOST_QUIT_S = 20.0       # no card for this long: quit
MAX_RUN_S = 60.0         # hard time limit


class Follower:
    """Decides what the car does. No hardware in here, so the tests can run it on a laptop."""

    def __init__(self):
        self.last_seen = None
        self.sightings = deque()                 # times the card was seen in the last SEEN_S
        self.driving = False
        self.steer = 0.0

    def step(self, card, dist_cm, now):
        """card: the card's observation in the car frame, or None. dist_cm: ultrasonic (-1/-2 = no echo).
        Returns (state, power, steer_deg)."""
        while self.sightings and now - self.sightings[0] > SEEN_S:
            self.sightings.popleft()
        if card is not None and 0 < card["forward"] and card["range"] <= MAX_CARD_M:
            self.sightings.append(now)
            self.last_seen = now
            if self.driving or len(self.sightings) >= SEEN_FRAMES:     # already driving: keep steering on every sighting
                # bearing + = card on the left. Servo + = wheels right. So the sign flips.
                self.steer = float(np.clip(-STEER_GAIN * card["bearing_deg"], -STEER_MAX_DEG, STEER_MAX_DEG))
                self.driving = card["range"] > (STOP_M if self.driving else GO_M)
                state = "following" if self.driving else "close"
            else:
                state = "checking"
        else:
            if self.last_seen is None or now - self.last_seen > LOST_S:
                self.driving = False
                state = "no card"
            else:
                state = "following" if self.driving else "checking"      # a few missed frames: carry on

        if 0 < dist_cm < ULTRASONIC_STOP_CM:
            self.driving = False
            state = "blocked"
        return state, (POWER if self.driving else 0), self.steer


class CardFinder:
    """Finds the card in one image. A second look, only if the first finds nothing, for poor light.

    The normal detector skips faint edges, so a dark or backlit card disappears. The second look averages
    each 2x2 block of pixels (less noise, less blur) and accepts fainter edges.
    """

    def __init__(self, card_id):
        self.card_id, self.second_looks = card_id, 0      # second_looks: sightings the first look had missed
        self.det, self.K = make_detector(), camera_matrix(F_PX, SIZE[0], SIZE[1])
        p = cv2.aruco.DetectorParameters()
        p.adaptiveThreshConstant = 3             # default 7: how much darker than its surroundings an edge must be
        p.minOtsuStdDev = 2.0                    # default 5: how much contrast the card must have inside
        self.det_dim = cv2.aruco.ArucoDetector(DICT, p)
        self.K_half = camera_matrix(F_PX / 2, SIZE[0] / 2, SIZE[1] / 2)

    def find(self, gray):
        """-> the card's observation in the car frame (the nearest, if there are two), or None."""
        card = self._nearest(measure(gray, self.det, self.K, SIDE_M))
        if card is None:
            half = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            card = self._nearest(measure(half, self.det_dim, self.K_half, SIDE_M))
            if card is not None:
                self.second_looks += 1
                card["corners"] = card["corners"] * 2        # back to full-size pixels, for the live view
        return card

    def _nearest(self, seen):
        cards = [to_car_frame(o, pan_left_deg=-PAN, tilt_down_deg=-TILT) for o in seen if o["id"] == self.card_id]
        return min(cards, key=lambda o: o["range"]) if cards else None


def follow(px, cam, card_id, dry_run=False, max_s=MAX_RUN_S, log=None, lost=None, view=None):
    """The loop. Returns why it ended. lost: a list that gets (seconds, image) each time the card is lost."""
    finder = CardFinder(card_id)
    brain, wd = Follower(), Watchdog(px)
    t0 = t_card = t_prev = time.time()
    power_now = frames = n_seen = 0
    slowest_ms, was = 0.0, ""
    wd.start()
    try:
        while True:
            frame = cam.capture_array()
            wd.kick()
            if wd.tripped:                       # motors are already off: never turn them on again
                return wd.tripped
            now = time.time()
            loop_ms, t_prev = (now - t_prev) * 1000, now
            slowest_ms = max(slowest_ms, loop_ms) if frames else 0.0      # 1st pass includes start-up
            frames += 1
            if now - t0 > max_s:
                return f"time limit ({max_s:.0f} s)"
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            card = finder.find(gray)
            t_card = now if card else t_card
            n_seen += card is not None
            if now - t_card > LOST_QUIT_S:
                return f"no card for {LOST_QUIT_S:.0f} s"

            dist = px.get_distance()
            state, power, steer = brain.step(card, dist, now)
            if wd.tripped:                       # it can also fire while we measure: check again before driving
                return wd.tripped
            if state == "no card" and was not in ("", "no card") and lost is not None and len(lost) < MAX_LOST_IMAGES:
                lost.append((now - t0, gray))
            was = state
            if not dry_run:
                px.set_dir_servo_angle(steer)
                if power != power_now:
                    px.forward(power) if power else px.stop()
                    power_now = power
            if view:
                view.offer(frame, [card] if card else [], phase=state,
                           info=f"card {card['range']:.2f} m away" if card else "")
            rng, brg = (card["range"], card["bearing_deg"]) if card else (float("nan"), float("nan"))
            print(f"\r{state:9s} card {rng:4.2f} m {brg:+4.0f} deg  steer {steer:+3.0f}  "
                  f"ultrasonic {dist:4.0f} cm   ", end="", flush=True)
            if log:
                log.writerow([round(now - t0, 3), state, round(rng, 3), round(brg, 1), round(steer, 1),
                              power, round(dist, 1), round(loop_ms, 1), round(float(gray[::8, ::8].mean()))])
    finally:
        wd.disarm()
        px.stop()
        px.set_dir_servo_angle(0)
        print(f"\ncard seen in {n_seen} of {frames} frames ({finder.second_looks} only on the second look), "
              f"slowest loop {slowest_ms:.0f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, default=CARD_ID, help="marker ID on the card (3-7)")
    ap.add_argument("--dry-run", action="store_true", help="never turn the motors on")
    ap.add_argument("--skip-doctor", action="store_true")
    args = ap.parse_args()

    if not args.skip_doctor:
        from doctor import run_checks                 # before Picarx(), same reason as in pi_drive.py
        if not run_checks(quick=True, use_imu=False):
            sys.exit("Preflight FAILED: fix the lines above (or --skip-doctor if you know why).")
    from picarx import Picarx
    px, cam, reason, lost, path, view = Picarx(), None, "Ctrl+C", [], None, LiveView()
    try:
        px.set_dir_servo_angle(0)
        px.set_cam_pan_angle(PAN)
        px.set_cam_tilt_angle(TILT)
        print(f"battery {battery_volts()} V")
        cam = open_camera(max_shutter_ms=SHUTTER_MS)
        print(exposure_line(cam))
        runs = Path(__file__).parent / "runs"
        runs.mkdir(exist_ok=True)
        path = runs / time.strftime("run-follow-%Y%m%d-%H%M%S.csv")      # run-* is already gitignored
        with open(path, "w", newline="") as f:
            log = csv.writer(f)
            log.writerow(["t", "state", "card_m", "bearing_deg", "steer_deg", "power", "ultrasonic_cm", "loop_ms", "brightness"])
            print(f"Hold card ID {args.id} facing the car." + ("  DRY RUN: motors stay off." if args.dry_run else ""))
            reason = follow(px, cam, args.id, args.dry_run, log=log, lost=lost, view=view)
    except KeyboardInterrupt:
        pass
    finally:
        px.stop()
        if cam:
            cam.stop()
        view.close(phase="stopped", reason=reason)
        print(f"STOP: {reason}")
        if lost:                                 # the motors are off by now
            folder = path.with_name(path.stem + "-frames")
            folder.mkdir()
            for t, gray in lost:
                cv2.imwrite(str(folder / f"lost_{t:05.1f}s.jpg"), gray)
            print(f"lost the card {len(lost)} times: images in demo/runs/{folder.name}")


if __name__ == "__main__":
    main()
