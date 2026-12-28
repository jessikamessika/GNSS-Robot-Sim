"""Sonar mode: the car drives around by itself with the ultrasonic and the gyro. No mat, no markers, no camera.

  python3 demo/sonar_mode.py             drive (up to 60 s or 4 m)
  python3 demo/sonar_mode.py --dry-run   motors never turn on: prints what it would do

FLOOR ONLY, never a table: it can't see an edge. Give it about 1 m of free floor ahead and to its right.
Start it SQUARE to the walls: a wall at an angle sends the sound away, so the car can't hear it and may bump it.

What it does:
  1. drive straight on the gyro heading
  2. something closer than STOP_CM: stop, listen again, back up, turn 90 deg right, carry on
  3. stop for good when it no longer knows well enough where it is

Two rules that make it more than obstacle avoidance:
  - No echo means UNKNOWN, not clear. The sensor hears nothing from empty floor, but also nothing from a
    sofa or a wall at an angle. So without an echo the car goes in short hops: drive, stop, listen, repeat.
  - It has no landmarks, so its position gets less certain with every metre and every turn (dead reckoning,
    like a traverse with no closing point). When its uncertainty circle passes LOST_M, it stops.

It also stops on Ctrl+C, after MAX_RUN_S or MAX_DRIVE_M, if it has no room to turn, if something pushes it off
course, if the gyro goes quiet, or if the loop hangs (same watchdog as pi_drive.py). Reversing is blind (no rear sensor), so it only backs
up over floor it has just driven, and never more than BACK_M.
"""
import argparse
import csv
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from doctor import IMU_BIAS_DPS
from heading import predict_drive, wrap_angle
from live_view import LiveView
from pi_drive import (Watchdog, make_heading, battery_volts, POWER, SPEED_MPS, STEER_RIGHT_DEG, HOLD_GAIN,
                      HOLD_MAX_DEG, IMU_STALE_S, K_SIGMA, Q_POS)
from safety import safety_radius

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.sim.kalman import KalmanFilter  # noqa: E402

# ---- Settings. [My read] = a starting point to tune on the car ------------------------------
STOP_CM = 20             # closer than this: stop. 5 more than pi_drive.py's backup stop, because the car rolls on
SLOW_CM = 45             # echo closer than this: hops instead of steady driving [My read]
FRESH_S = 0.5            # an echo counts for this long. Older than that = unknown
HOP_S = 0.3              # a hop: this long listening, then this long driving, so half speed on average
                         # (half motor POWER isn't half speed: picarx turns power 20 into 60% and 10 into 55%)
LISTEN_S = 0.5           # stand still and listen this long before backing up, and again before turning
BACK_M = 0.25            # most it ever backs up in one go
BACK_S = 1.2             # ...and the time limit on that
BUMP_DEG = 20            # driving straight but turned this far off course: something is pushing it [My read, untested]
TURN_ROOM_CM = 28        # free floor the nose needs to turn 90 deg. About 17 for the front corner's arc [estimate] + margin
TURN_DEG = 90
TURN_DONE_DEG = 10       # the steady driving after the turn corrects the last few degrees
TURN_MAX_M = 0.75        # a 90 deg turn takes about 0.4 m of driving. This much and not done = stuck, or wheels off the ground
LOST_M = 0.35            # uncertainty circle (K_SIGMA sigma) bigger than this: it's lost, so it stops [My read]
Q_HOP = 0.03             # m per sqrt(s) while hopping or backing up: starts and stops are less exact [My read]
Q_TURN = 0.06            # m per sqrt(s) in a turn. Dec 23: one blind turn ended 21 cm off with a 12 cm buffer.
                         # 0.06 makes one turn add enough to cover that error
BIAS_OFF_DPS = 0.5       # gyro bias this far from normal: the car moved while calibrating (same limit as doctor.py)
CAL_TRIES = 3
MAX_RUN_S = 60.0
MAX_DRIVE_M = 4.0        # a backstop: with a turn or two, LOST_M normally ends the run first
LOOP_S = 0.06            # one ping per loop. The HC-SR04 manual asks for more than 60 ms between pings
# ---------------------------------------------------------------------------------------------


class Explorer:
    """Decides what the car does. No hardware in here, so the tests can run it on a laptop.

    Phases: go -> (something close) listen -> back -> room -> turn -> go ...
    When the run is over, `reason` says why.
    """

    def __init__(self, h0=0.0, max_s=MAX_RUN_S, max_m=MAX_DRIVE_M):
        self.max_s, self.max_m = max_s, max_m
        self.target = h0                 # heading to hold, radians
        self.phase, self.reason = "go", ""
        self.t0 = self.t_phase = self.t_hop = None
        self.echoes = []                 # (time, cm) of the echoes from the last FRESH_S
        self.heard = []                  # echoes heard while standing still, cm
        self.turned_m = 0.0
        self.runway = 0.0                # floor just driven in a straight line behind the car, metres
        self.driven = self.backed = 0.0
        self.hit_cm, self.avoided, self.resume = 0.0, 0, "go"

    def step(self, dist_cm, h, moved_m, sigma_circle_m, now):
        """dist_cm: ultrasonic (-1/-2 = no echo). h: heading, rad. moved_m: since the last step (- = backwards).
        Returns (state, power, steer_deg). Negative power = reverse."""
        if self.t0 is None:
            self.t0 = self.t_phase = self.t_hop = now
        self.driven += abs(moved_m)
        self.echoes = [(t, d) for t, d in self.echoes if now - t <= FRESH_S]
        if dist_cm > 0:
            self.echoes.append((now, dist_cm))

        if self.reason:
            return "done", 0, 0.0
        if sigma_circle_m > LOST_M:
            return self._end(f"LOST: I could be {sigma_circle_m*100:.0f} cm from where I think I am "
                             f"(limit {LOST_M*100:.0f}). No landmark to check against, so I stop")
        if now - self.t0 > self.max_s:
            return self._end(f"time limit ({self.max_s:.0f} s)")
        if self.driven > self.max_m:
            return self._end(f"distance limit ({self.max_m:.1f} m)")
        return getattr(self, "_" + self.phase)(dist_cm, h, moved_m, now)

    def _end(self, why):
        self.reason, self.phase = why, "done"
        return "done", 0, 0.0

    def _to(self, phase, now):
        self.phase, self.t_phase = phase, now

    def _pace(self, now):
        """How boldly to drive: (state, power). Steady only with a fresh echo from far away.
        The nearest fresh echo counts: on Dec 26 a wall at 117 cm sometimes read 240 (a double bounce)."""
        nearest = min((d for _, d in self.echoes), default=None)
        if nearest is not None and nearest > SLOW_CM:
            self.t_hop = now                                     # the next hop starts by listening
            return "clear", POWER
        hopping = (now - self.t_hop) % (2 * HOP_S) >= HOP_S
        return ("unknown" if nearest is None else "near"), (POWER if hopping else 0)

    def _blocked(self, dist_cm, now):
        self.resume = self.phase
        self.heard, self.hit_cm = [], dist_cm
        self._to("listen", now)
        return "blocked", 0, 0.0

    def _go(self, dist_cm, h, moved_m, now):
        self.runway += moved_m
        if 0 < dist_cm < STOP_CM:
            return self._blocked(dist_cm, now)
        err_deg = float(np.degrees(wrap_angle(self.target - h)))       # + = need to turn left. Servo + = right
        if abs(err_deg) > BUMP_DEG:
            return self._end(f"pushed {abs(err_deg):.0f} deg off course: probably touching something it can't hear")
        state, power = self._pace(now)
        return state, power, float(np.clip(-HOLD_GAIN * err_deg, -HOLD_MAX_DEG, HOLD_MAX_DEG))

    def _listen(self, dist_cm, h, moved_m, now):
        """Stopped. Was it real? Only clear echoes from farther away say no. Silence doesn't."""
        if dist_cm > 0:
            self.heard.append(dist_cm)
        if now - self.t_phase < LISTEN_S:
            return "blocked", 0, 0.0
        if len(self.heard) >= 2 and min(self.heard) > STOP_CM + 5:
            self._to(self.resume, now)
            self.t_hop = now
            return "blocked", 0, 0.0
        self.hit_cm = min([self.hit_cm, *self.heard])
        if self.resume == "turn":
            return self._end(f"boxed in: something {self.hit_cm:.0f} cm ahead in the middle of a turn")
        self.backed = 0.0
        self._to("back", now)
        return "blocked", 0, 0.0

    def _back(self, dist_cm, h, moved_m, now):
        self.backed -= moved_m
        self.runway += moved_m
        if self.backed >= BACK_M or self.runway <= 0.02 or now - self.t_phase > BACK_S:
            self.heard = []
            self._to("room", now)
            return "back", 0, 0.0
        return "back", -POWER, 0.0

    def _room(self, dist_cm, h, moved_m, now):
        """Standing still again: is there room to turn?"""
        if dist_cm > 0:
            self.heard.append(dist_cm)
        if now - self.t_phase < LISTEN_S:
            return "room?", 0, 0.0
        room = min(self.heard) if self.heard else self.hit_cm + self.backed * 100
        if room < TURN_ROOM_CM:
            return self._end(f"boxed in: {room:.0f} cm ahead, needs {TURN_ROOM_CM} to turn")
        self.avoided += 1
        self.target = float(wrap_angle(self.target - np.radians(TURN_DEG)))      # right turn = heading goes down
        self.echoes, self.turned_m = [], 0.0
        self.t_hop = now
        self._to("turn", now)
        return "room?", 0, STEER_RIGHT_DEG

    def _turn(self, dist_cm, h, moved_m, now):
        self.turned_m += moved_m
        left_deg = float(np.degrees(wrap_angle(h - self.target)))
        if left_deg < TURN_DONE_DEG:
            self.runway = 0.0                    # what's straight behind it now is floor it hasn't driven
            self._to("go", now)
            return "turn", 0, 0.0
        if 0 < dist_cm < STOP_CM:
            return self._blocked(dist_cm, now)
        if self.turned_m > TURN_MAX_M:
            return self._end(f"turn not finished after {TURN_MAX_M:.2f} m of driving (stuck, or wheels off the ground?)")
        return "turn", self._pace(now)[1], STEER_RIGHT_DEG


def explore(px, head, max_s=MAX_RUN_S, max_m=MAX_DRIVE_M, dry_run=False, log=None, view=None):
    """The loop. Returns why it ended. Position: x = ahead of the start, y = left of it, metres."""
    brain, wd = Explorer(head.snapshot()[0], max_s, max_m), Watchdog(px)
    kf = KalmanFilter([0.0, 0.0], np.zeros((2, 2)))       # the start is the origin, so no doubt about it yet
    t0 = t_prev = time.time()
    power_now, phase_now, q = 0, "go", Q_POS
    loops = echoes = silent_go = go = 0
    slowest_ms, closest = 0.0, float("inf")
    wd.start()
    try:
        while True:
            dist = px.get_distance()
            wd.kick()
            if wd.tripped:                       # motors are already off: never turn them on again
                return wd.tripped
            now = time.time()
            dt, t_prev = now - t_prev, now
            slowest_ms = max(slowest_ms, dt * 1000)
            loops += 1
            echoes += dist > 0
            closest = min(closest, dist) if dist > 0 else closest
            if head.age() > IMU_STALE_S:
                return f"imu stale: no gyro reading for {head.age()*1000:.0f} ms ({head.error or 'no error text'})"

            # dead reckoning: commanded speed + gyro heading. Nothing ever corrects it, so P only grows
            h, var = head.snapshot()
            speed = SPEED_MPS * np.sign(power_now)
            if power_now:
                predict_drive(kf, speed, SimpleNamespace(h=h, var=var), dt, q)
            circle = safety_radius(kf.P, K_SIGMA)

            state, power, steer = brain.step(dist, h, speed * dt, circle, now)
            go += state in ("clear", "near", "unknown")
            silent_go += state == "unknown"
            q = Q_TURN if brain.phase == "turn" else Q_POS if state == "clear" else Q_HOP
            if wd.tripped:                       # it can also fire while we measure: check again before driving
                return wd.tripped
            if not dry_run:
                px.set_dir_servo_angle(steer)
                if power != power_now or brain.phase != phase_now:     # picarx sets each wheel's share when told to drive
                    if power > 0:
                        px.forward(power)
                    elif power < 0:
                        px.backward(-power)
                    else:
                        px.stop()
            power_now, phase_now = power, brain.phase

            print(f"\r{state:8s} ultrasonic {dist:4.0f} cm  x {kf.x[0]:+5.2f} y {kf.x[1]:+5.2f} m  "
                  f"could be off by {circle*100:3.0f} cm  heading {np.degrees(h):+5.0f}   ", end="", flush=True)
            if log is not None:
                log.writerow([round(now - t0, 3), state, round(dist, 1), power, round(steer, 1),
                              round(kf.x[0], 4), round(kf.x[1], 4), round(circle, 4),
                              round(float(np.degrees(h)), 2), round(brain.driven, 3), round(dt * 1000, 1)])
            if view:
                view.offer(kf=kf, h=h, phase=state, off_m=round(circle, 3),
                           info=f"echo {dist:.0f} cm" if dist > 0 else "no echo")
            if brain.reason:
                return brain.reason
            time.sleep(max(0.0, LOOP_S - (time.time() - now)))
    finally:
        wd.disarm()
        px.stop()
        px.set_dir_servo_angle(0)
        print(f"\nestimate: {kf.x[0]*100:+.0f} cm ahead of the start, {kf.x[1]*100:+.0f} cm to the left, "
              f"could be off by {safety_radius(kf.P, K_SIGMA)*100:.0f} cm. Heading {np.degrees(head.snapshot()[0]):+.0f} deg")
        print(f"drove {brain.driven:.2f} m, avoided {brain.avoided}, closest echo {closest:.0f} cm, echoes {echoes}/{loops}, "
              f"no echo for {100 * silent_go / max(1, go):.0f}% of the driving, slowest loop {slowest_ms:.0f} ms")


def steady_heading():
    """Calibrate the gyro, and again if the car moved meanwhile. None if it never works.
    Dec 27: one run got -0.40 deg/s instead of +0.84, and then "turned" 10 deg in 8 s while standing still.
    On the mat a marker would fix that. Here nothing does."""
    for _ in range(CAL_TRIES):
        head = make_heading(True, 0.0)               # 3 s: the car must stand still
        bias = float(np.degrees(head.tracker.bias))
        if abs(bias - IMU_BIAS_DPS) <= BIAS_OFF_DPS:
            return head
        head.stop()
        print(f"  that's not normal (about {IMU_BIAS_DPS:+.1f}): the car probably moved. Hands off, trying again.")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="never turn the motors on (the position on screen is what it would have driven)")
    ap.add_argument("--max-m", type=float, default=MAX_DRIVE_M, metavar="M", help="stop after driving this far")
    ap.add_argument("--skip-doctor", action="store_true")
    args = ap.parse_args()

    if not args.skip_doctor:
        from doctor import run_checks                 # before Picarx(), same reason as in pi_drive.py
        if not run_checks(quick=True, use_imu=True):
            sys.exit("Preflight FAILED: fix the lines above (or --skip-doctor if you know why).")
    from picarx import Picarx
    px, head, reason, view = Picarx(), None, "Ctrl+C", LiveView(limit_m=LOST_M)
    try:
        px.set_dir_servo_angle(0)
        head = steady_heading()
        print(f"battery {battery_volts()} V")         # after the calibration: right after Picarx() it read nonsense
        if head is None:
            reason = f"gyro calibration failed {CAL_TRIES} times. Keep the car still, then check: python3 demo/imu.py --still 60"
            return
        runs = Path(__file__).parent / "runs"
        runs.mkdir(exist_ok=True)
        path = runs / time.strftime("run-sonar-%Y%m%d-%H%M%S.csv")       # run-* is already gitignored
        with open(path, "w", newline="") as f:
            log = csv.writer(f)
            log.writerow(["t", "state", "ultrasonic_cm", "power", "steer_deg", "x", "y", "circle_m",
                          "heading_deg", "driven_m", "loop_ms"])
            if args.dry_run:
                print("DRY RUN: motors stay off.")
            reason = explore(px, head, max_m=args.max_m, dry_run=args.dry_run, log=log, view=view)
    except KeyboardInterrupt:
        pass
    finally:
        px.stop()
        if head:
            head.stop()
        view.close(phase="stopped", reason=reason)
        print(f"STOP: {reason}")


if __name__ == "__main__":
    main()
