"""Parked-car vision check: what does the car see, how sure is it, and how long does each look take?
The motors are never touched.

Usage (on the Pi, from the repo root):
  python3 vision/spot.py                          off-the-shelf model, prints everything it recognizes
  python3 vision/spot.py --model models/pallet    your trained model, only the targets in targets.py
  python3 vision/spot.py --images some/folder     use saved pictures instead of the camera
Add --seconds 60 to run longer. The best picture is saved to vision/last_spot.jpg.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from spotter import Spotter, draw  # noqa: E402
from targets import CLASSES, active_targets  # noqa: E402

CAR_SPEED_MS = 0.26        # measured on the car, Dec 2026


def camera_frames(seconds):
    sys.path.insert(0, str(HERE.parent / "demo"))
    from pi_see_markers import open_camera          # the camera setup the car already uses
    cam = open_camera()
    end = time.monotonic() + seconds
    try:
        while time.monotonic() < end:
            yield cam.capture_array()
    finally:
        cam.stop()


def image_frames(folder):
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not files:
        sys.exit(f"no pictures in {folder}")
    for f in files:
        frame = cv2.imread(str(f))
        if frame is None:
            print(f"skipped {f.name}: can't read it")
            continue
        print(f.name, end="  ")
        yield frame


def pi_health():
    """CPU temperature and whether the Pi slowed itself down. Empty when this isn't a Pi."""
    try:
        run = lambda *a: subprocess.run(["vcgencmd", *a], capture_output=True, text=True, timeout=5).stdout.strip()
        return f"{run('measure_temp')}, {run('get_throttled')} (0x0 = never slowed down)"
    except (OSError, subprocess.TimeoutExpired):
        return ""


def speed_report(ms):
    """ms: how long each look took. The first few are warm-up, so they're left out when there are enough."""
    ms = np.array(ms[3:] if len(ms) > 10 else ms)
    typical, slow = np.percentile(ms, [50, 95])
    return (f"{len(ms)} looks: typical {typical:.0f} ms, slowest 5% over {slow:.0f} ms\n"
            f"at {CAR_SPEED_MS} m/s the car moves {typical / 10 * CAR_SPEED_MS:.1f} cm during a typical look, "
            f"{slow / 10 * CAR_SPEED_MS:.1f} cm during a slow one (camera and braking delays not included)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/yolo26n", help="folder inside vision/, or a full path")
    ap.add_argument("--images", help="folder of pictures to use instead of the camera")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--threads", type=int, default=4, help="processor cores to use (the Pi 5 has 4)")
    args = ap.parse_args()

    spotter = Spotter(HERE / args.model, threads=args.threads)
    if list(spotter.names.values()) == CLASSES:         # our own model: use the switches in targets.py
        spotter.wanted = active_targets()
    print("looking for:", ", ".join(spotter.wanted) if len(spotter.wanted) < 10 else f"{len(spotter.wanted)} kinds of object")

    times, best, last_print = [], None, 0.0
    try:
        for frame in image_frames(args.images) if args.images else camera_frames(args.seconds):
            t0 = time.perf_counter()
            seen = spotter.spot(frame)
            times.append((time.perf_counter() - t0) * 1000)
            if args.images or time.monotonic() - last_print > 0.5:
                print("   ".join(f"{d.name} {d.conf:.0%}" for d in seen) or "nothing")
                last_print = time.monotonic()
            if best is None or (seen and (not best[1] or seen[0].conf >= best[1][0].conf)):
                best = (frame.copy(), seen)
    except KeyboardInterrupt:
        pass
    if not times:
        sys.exit("no pictures came in")
    print("\n" + speed_report(times))
    if pi_health():
        print(pi_health())
    out = HERE / "last_spot.jpg"
    cv2.imwrite(str(out), draw(*best))
    print("saved", out)


if __name__ == "__main__":
    main()
