"""Tests for the Dec 20 safe stops: watchdog + stale gyro. Fakes only, no car.
Run: python3 -m pytest demo/test_safe_stop.py -q"""
import sys
import time
import types

sys.modules.setdefault("picamera2", types.SimpleNamespace(Picamera2=None))   # pi_drive imports it at the top

from heading import HeadingTracker  # noqa: E402
from imu import HeadingThread  # noqa: E402
from pi_drive import Watchdog  # noqa: E402


class FakeCar:
    def __init__(self):
        self.stops = 0

    def stop(self):
        self.stops += 1


class FlakyGyro:
    """Answers `good` times, then raises like a pulled SDA wire."""

    def __init__(self, good):
        self.good = good

    def yaw_rate(self):
        if self.good <= 0:
            raise OSError(121, "Remote I/O error")
        self.good -= 1
        return 0.0


def test_watchdog_stops_motors_when_loop_hangs():
    px = FakeCar()
    wd = Watchdog(px, timeout=0.1)
    wd.start()
    time.sleep(0.25)                # loop "stuck in capture_array": no kick
    assert px.stops >= 1 and "watchdog" in wd.tripped
    wd.disarm()


def test_watchdog_quiet_while_kicked():
    px = FakeCar()
    wd = Watchdog(px, timeout=0.1)
    wd.start()
    for _ in range(10):
        wd.kick()
        time.sleep(0.03)
    wd.disarm()
    assert px.stops == 0 and wd.tripped == ""


def test_heading_thread_survives_i2c_error_and_reports_stale():
    th = HeadingThread(FlakyGyro(good=5), HeadingTracker(), hz=100)
    th.start()
    time.sleep(0.4)
    assert th.is_alive()            # before Dec 20 the thread died here and the heading froze silently
    assert th.error and "gyro read failed" in th.error
    assert th.age() > 0.25          # pi_drive's IMU_STALE_S would stop the car
    th.stop()


def test_heading_thread_fresh_when_healthy():
    th = HeadingThread(FlakyGyro(good=10_000), HeadingTracker(), hz=100)
    th.start()
    time.sleep(0.2)
    assert th.age() < 0.05 and th.error is None
    th.stop()
