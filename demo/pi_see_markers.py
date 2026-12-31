"""Pi camera marker check, headless (no screen needed). Run over SSH on the car.

Usage (from the repo root):
  python3 demo/pi_see_markers.py                 print ID, range, bearing for every marker seen
  python3 demo/pi_see_markers.py --calibrate 0.50   marker exactly 0.50 m ahead: prints F_PX for this camera
  python3 demo/pi_see_markers.py --save          also writes demo/last_frame.jpg (copy it to the Mac to look)
  python3 demo/pi_see_markers.py --spacing       distance between each pair of markers seen (check bar)
  python3 demo/pi_see_markers.py --pose          first point the camera at the mat pose (car_frame.py)
  python3 demo/pi_see_markers.py --pan -25       ...or try another pan/tilt (also --tilt -25). Run `sudo -v` first.
Ctrl+C to quit.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from picamera2 import Picamera2

from live_view import LiveView
from markers import make_detector, camera_matrix, measure

SIDE_M = 0.070            # black square side on the mat, ruler-measured
F_PX = 1221                # placeholder: replace with the --calibrate result for the Pi camera
SIZE = (1296, 972)        # full field of view on the ov5647 (2x2 binned mode)


def open_camera(size=SIZE, max_shutter_ms=None, denoise=True):
    """max_shutter_ms: the longest exposure allowed. None = no limit (automatic goes to about 30 ms in dim light).
    Short = less blur while the car moves, but a noisier image. The gain stays automatic either way.
    In bright light automatic is already shorter than the limit, so it's left alone (a fixed 8 ms could
    turn a sunny mat white).
    denoise: False turns off the camera's noise reduction. It averages over frames, so while the car moves it
    can smear marker edges (Dec 30: markers missed while driving in dim light)."""
    cam = Picamera2()
    config = {"main": {"size": size, "format": "RGB888"}}
    if not denoise:
        from libcamera import controls                   # comes with picamera2 on the Pi
        config["controls"] = {"NoiseReductionMode": controls.draft.NoiseReductionModeEnum.Off}
    cam.configure(cam.create_video_configuration(**config))
    cam.start()
    time.sleep(1.0)       # let exposure settle
    if max_shutter_ms and cam.capture_metadata()["ExposureTime"] > max_shutter_ms * 1000:     # microseconds
        cam.set_controls({"ExposureTime": int(max_shutter_ms * 1000)})
        time.sleep(0.7)   # let the gain catch up
    return cam


def side_px(corners):
    """Mean side length of one detected marker, in pixels."""
    c = np.asarray(corners, dtype=float)
    return float(np.mean(np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1)))


def spacing_line(seen):
    """Check bar: 3D distance between every pair of markers the camera sees.
    Compare with the tape-measured spacing on the mat. It doesn't depend on where the car
    is or how the camera is tilted, so it checks F_PX and SIDE_M on their own."""
    if len(seen) < 2:
        return "need 2 markers in view, seeing: " + (" ".join(f'ID {m["id"]}' for m in seen) or "none")
    parts = []
    for i, a in enumerate(seen):
        for b in seen[i + 1:]:
            d = np.linalg.norm([a["forward"] - b["forward"], a["left"] - b["left"],
                                a["down"] - b["down"]])
            ids = sorted([a["id"], b["id"]])
            parts.append(f"{ids[0]}-{ids[1]}: {d:.3f} m")
    return "   ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", type=float, metavar="DIST_M",
                    help="known distance (m) from camera to a marker facing it square-on")
    ap.add_argument("--save", action="store_true", help="save demo/last_frame.jpg each second")
    ap.add_argument("--pose", action="store_true", help="set the mat pose from car_frame.py first")
    ap.add_argument("--pan", type=float, help="pan setting to try (Jess's car: negative = left)")
    ap.add_argument("--tilt", type=float, help="tilt setting to try (Jess's car: negative = down)")
    ap.add_argument("--spacing", action="store_true",
                    help="print the measured distance between every pair of markers in view")
    args = ap.parse_args()

    if args.pose or args.pan is not None or args.tilt is not None:
        from car_frame import PAN_SETTING, TILT_SETTING, aim_camera
        from picarx import Picarx                         # needs `sudo -v` first
        px = Picarx()
        pan = PAN_SETTING if args.pan is None else args.pan
        tilt = TILT_SETTING if args.tilt is None else args.tilt
        aim_camera(px, pan, tilt)                          # adds calibrate.py's hidden nudge, if any
        px.set_dir_servo_angle(0)
        print(f"camera pose: pan {pan:+.0f}, tilt {tilt:+.0f}")
        time.sleep(0.5)

    cam = open_camera()
    det = make_detector()
    K = camera_matrix(F_PX, SIZE[0], SIZE[1])
    f_samples, last_save = [], 0.0
    view = LiveView()                                    # for the phone page. Off when run over SSH
    try:
        while True:
            frame = cam.capture_array()                  # RGB888 = BGR byte order, what OpenCV expects
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            seen = measure(gray, det, K, SIDE_M)
            view.offer(frame, seen, phase="see markers")
            if args.calibrate:
                for m in seen:
                    f_samples.append(side_px(m["corners"]) * args.calibrate / SIDE_M)
                if f_samples:
                    print(f"F_PX = {np.median(f_samples[-30:]):.0f}   ({len(f_samples)} samples)")
                else:
                    print("no marker")
            elif args.spacing:
                print(spacing_line(seen))
            else:
                print("   ".join(f'ID {m["id"]}: {m["range"]:.2f} m, {m["bearing_deg"]:+.0f} deg'
                                 for m in seen) or "no marker")
            if args.save and time.time() - last_save > 1.0:
                frame = frame.copy()                         # the live view may still be reading the original
                for m in seen:
                    cv2.polylines(frame, [m["corners"].astype(int)], True, (0, 255, 0), 3)
                cv2.imwrite(str(Path(__file__).parent / "last_frame.jpg"), frame)
                last_save = time.time()
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()
        view.close(phase="stopped")


if __name__ == "__main__":
    main()
