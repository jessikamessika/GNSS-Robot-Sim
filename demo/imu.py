"""Read yaw rate (gyro z) from the MPU-6050 (address 0x68) on the Robot HAT's I2C port.
Raw registers over smbus2, no extra library.

Gives rad/s, counter-clockwise positive when seen from above (same as landmarks.py),
after YAW_SIGN. Check the sign once with:  python3 demo/imu.py --check

Usage on the Pi (repo root):
  python3 demo/imu.py --check        live heading; turn the car by hand and watch it
  python3 demo/imu.py --still 60     sit still 60 s: prints bias, noise and drift (for q)
"""
import argparse
import threading
import time

import numpy as np

YAW_SIGN = +1        # flip to -1 if turning LEFT makes the heading go DOWN in --check
I2C_BUS = 1          # Robot HAT I2C = the Pi's GPIO2/GPIO3 bus = /dev/i2c-1


class MPU6050:
    ADDR = 0x68
    PWR_MGMT_1, CONFIG, GYRO_CONFIG, GYRO_ZOUT_H = 0x6B, 0x1A, 0x1B, 0x47
    LSB_PER_DPS = 131.0          # +-250 deg/s range (GYRO_CONFIG = 0), per the datasheet
    DLPF_CFG = 3                 # built-in low-pass filter: gyro bandwidth 42 Hz, 4.8 ms delay
                                 # (Register Map rev 4.0, register 26). Reset value 0 = 256 Hz,
                                 # which lets motor vibration through faster than we read (100 Hz).

    def __init__(self):
        from smbus2 import SMBus
        self.bus = SMBus(I2C_BUS)
        self.bus.write_byte_data(self.ADDR, self.PWR_MGMT_1, 0x00)   # wake up (it boots asleep)
        self.bus.write_byte_data(self.ADDR, self.GYRO_CONFIG, 0x00)  # +-250 deg/s, finest steps
        self.bus.write_byte_data(self.ADDR, self.CONFIG, self.DLPF_CFG)  # 42 Hz low-pass
        time.sleep(0.1)

    def yaw_rate(self):
        hi, lo = self.bus.read_i2c_block_data(self.ADDR, self.GYRO_ZOUT_H, 2)
        raw = (hi << 8) | lo
        if raw >= 0x8000:                       # 16-bit two's complement -> negative
            raw -= 0x10000
        return YAW_SIGN * np.radians(raw / self.LSB_PER_DPS)


def open_imu():
    """Open the MPU-6050, with a clear message if it isn't on the bus."""
    try:
        return MPU6050()
    except OSError:
        raise RuntimeError("No MPU-6050 at 0x68. Run: i2cdetect -y 1")


def collect(imu, seconds, hz=100):
    """Read the gyro for `seconds`. Returns (times, rates) as arrays."""
    ts, rs = [], []
    t_end = time.time() + seconds
    while time.time() < t_end:
        ts.append(time.time())
        rs.append(imu.yaw_rate())
        time.sleep(1.0 / hz)
    return np.array(ts), np.array(rs)


class HeadingThread(threading.Thread):
    """Reads the gyro ~100 times a second in the background and runs tracker.predict on
    every reading, so the heading keeps up with turns however slow the camera is.

    Use snapshot() to read the heading and backsight() to fuse a two-marker heading;
    both take the lock so the two threads never touch the tracker at the same time.
    """

    def __init__(self, imu, tracker, hz=100):
        super().__init__(daemon=True)
        self.imu, self.tracker, self.period = imu, tracker, 1.0 / hz
        self.lock = threading.Lock()
        self.reads, self.t_start, self.running = 0, None, True
        self.last_ok = time.time()     # time of the last good gyro reading (for the watchdog)
        self.error = None              # set if the gyro stops answering (e.g. a loose jumper)

    def run(self):
        t_prev = self.t_start = time.time()
        while self.running:
            try:
                rate = self.imu.yaw_rate()
            except OSError as e:
                # I2C error: wire loose or chip unpowered. Before Dec 20 this killed the thread
                # silently and the heading froze. Now: remember it, keep retrying, and let
                # age() tell the drive loop the heading is stale.
                self.error = f"gyro read failed: {e}"
                time.sleep(self.period)
                continue
            now = time.time()
            with self.lock:
                self.tracker.predict(rate, now - t_prev)
            t_prev = self.last_ok = now
            self.reads += 1
            time.sleep(max(0.0, self.period - (time.time() - now)))

    def age(self):
        """Seconds since the last good gyro reading. Normal: ~0.01. Large = heading is stale."""
        return time.time() - self.last_ok

    def snapshot(self):
        """(heading rad, variance rad^2), consistent with each other."""
        with self.lock:
            return self.tracker.h, self.tracker.var

    def backsight(self, z, r_var):
        with self.lock:
            self.tracker.update(z, r_var)

    @property
    def hz(self):
        return self.reads / max(1e-6, time.time() - (self.t_start or time.time()))

    def stop(self):
        self.running = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--still", type=float, metavar="SECONDS")
    args = ap.parse_args()
    imu = open_imu()
    print("IMU:", type(imu).__name__)

    if args.still:
        print(f"Keep the car still for {args.still:.0f} s...")
        t, r = collect(imu, args.still)
        cal = t < t[0] + 3.0                                   # first 3 s = bias, like the demo does
        bias = r[cal].mean()
        rest_t, rest_r = t[~cal], r[~cal]
        heading = np.cumsum((rest_r - bias)[1:] * np.diff(rest_t))
        span = rest_t[-1] - rest_t[0]
        print(f"bias  {np.degrees(bias):+.3f} deg/s   (HeadingTracker.calibrate_bias removes this)")
        print(f"noise {np.degrees(r.std()):.3f} deg/s (1 sigma per reading)")
        print(f"drift over the last {span:.0f} s after a 3 s bias calibration: "
              f"{np.degrees(heading[-1]):+.2f} deg -> q ~ {np.degrees(heading[-1])**2 / span:.3f} deg^2/s")
        return

    # Plain integration here (no HeadingTracker), so this check works before you write heading.py.
    print("Calibrating bias: keep still 3 s...")
    bias = collect(imu, 3.0)[1].mean()
    print("Go: turn the car by hand. LEFT turn should go UP. Ctrl+C to quit.")
    heading, t_prev = 0.0, time.time()
    try:
        while True:
            time.sleep(0.01)
            now = time.time()
            heading += (imu.yaw_rate() - bias) * (now - t_prev)
            t_prev = now
            print(f"\rheading {np.degrees(heading):+7.1f} deg ", end="", flush=True)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
