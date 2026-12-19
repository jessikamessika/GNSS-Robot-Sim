"""Read yaw rate (gyro z) from the IMU on the Robot HAT's I2C port. Works with either chip:

  MPU-6050 (address 0x68): raw registers over smbus2, no extra library.
  BNO085   (address 0x4A): Adafruit's adafruit-circuitpython-bno08x library.

Both give rad/s, counter-clockwise positive when seen from above (same as landmarks.py),
after YAW_SIGN. Check the sign once with:  python3 demo/imu.py --check

Usage on the Pi (repo root):
  python3 demo/imu.py --check        live heading; turn the car by hand and watch it
  python3 demo/imu.py --still 60     sit still 60 s: prints bias, noise and drift (for q)
"""
import argparse
import time

import numpy as np

YAW_SIGN = +1        # flip to -1 if turning LEFT makes the heading go DOWN in --check
I2C_BUS = 1          # Robot HAT I2C = the Pi's GPIO2/GPIO3 bus = /dev/i2c-1


class MPU6050:
    ADDR = 0x68
    PWR_MGMT_1, GYRO_CONFIG, GYRO_ZOUT_H = 0x6B, 0x1B, 0x47
    LSB_PER_DPS = 131.0          # +-250 deg/s range (GYRO_CONFIG = 0), per the datasheet

    def __init__(self):
        from smbus2 import SMBus
        self.bus = SMBus(I2C_BUS)
        self.bus.write_byte_data(self.ADDR, self.PWR_MGMT_1, 0x00)   # wake up (it boots asleep)
        self.bus.write_byte_data(self.ADDR, self.GYRO_CONFIG, 0x00)  # +-250 deg/s, finest steps
        time.sleep(0.1)

    def yaw_rate(self):
        hi, lo = self.bus.read_i2c_block_data(self.ADDR, self.GYRO_ZOUT_H, 2)
        raw = (hi << 8) | lo
        if raw >= 0x8000:                       # 16-bit two's complement -> negative
            raw -= 0x10000
        return YAW_SIGN * np.radians(raw / self.LSB_PER_DPS)


class BNO085:
    ADDR = 0x4A

    def __init__(self):
        import board
        import busio
        from adafruit_bno08x import BNO_REPORT_GYROSCOPE
        from adafruit_bno08x.i2c import BNO08X_I2C
        i2c = busio.I2C(board.SCL, board.SDA, frequency=400000)
        self.bno = BNO08X_I2C(i2c)
        self.bno.enable_feature(BNO_REPORT_GYROSCOPE)   # calibrated gyro, rad/s

    def yaw_rate(self):
        return YAW_SIGN * float(self.bno.gyro[2])


def open_imu():
    """Find whichever chip is on the bus."""
    from smbus2 import SMBus
    with SMBus(I2C_BUS) as bus:
        found = []
        for addr in (MPU6050.ADDR, BNO085.ADDR):
            try:
                bus.read_byte(addr)
                found.append(addr)
            except OSError:
                pass
    if MPU6050.ADDR in found:
        return MPU6050()
    if BNO085.ADDR in found:
        return BNO085()
    raise RuntimeError("No IMU at 0x68 or 0x4A. Run: i2cdetect -y 1")


def collect(imu, seconds, hz=100):
    """Read the gyro for `seconds`. Returns (times, rates) as arrays."""
    ts, rs = [], []
    t_end = time.time() + seconds
    while time.time() < t_end:
        ts.append(time.time())
        rs.append(imu.yaw_rate())
        time.sleep(1.0 / hz)
    return np.array(ts), np.array(rs)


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
