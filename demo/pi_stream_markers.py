"""Stream the car's marker detections (and a small camera view) live to Foxglove on your laptop.
Nothing is saved to the SD card. Run over SSH on the car.

Usage (from the repo root, on the Pi):
  python3 demo/pi_stream_markers.py            markers + camera at ~5 Hz
  python3 demo/pi_stream_markers.py --no-image markers only (lightest on Wi-Fi)
Then on the laptop: Foxglove -> Open connection -> Foxglove WebSocket -> ws://<pi-address>:8765
Ctrl+C to quit.
"""
import argparse
import time

import cv2
import foxglove
from foxglove.messages import CompressedImage

from markers import make_detector, camera_matrix, measure
from pi_see_markers import open_camera, SIDE_M, F_PX, SIZE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-image", action="store_true", help="skip the camera stream")
    ap.add_argument("--hz", type=float, default=5.0, help="messages per second")
    args = ap.parse_args()

    # host 0.0.0.0 = reachable from other devices. The default (127.0.0.1) only accepts the Pi itself.
    server = foxglove.start_server(name="picar-x", host="0.0.0.0", port=8765)
    cam = open_camera()
    det = make_detector()
    K = camera_matrix(F_PX, SIZE[0], SIZE[1])
    period = 1.0 / args.hz
    print("Streaming on port 8765. Ctrl+C to stop.")
    try:
        while True:
            t0 = time.time()
            frame = cam.capture_array()                      # RGB888 = BGR byte order for OpenCV
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            seen = measure(gray, det, K, SIDE_M)

            # Plain JSON topic: shows in Foxglove's Raw Messages, Plot and Table panels.
            foxglove.log("/markers", {
                "t": t0,
                "count": len(seen),
                "markers": [{k: m[k] for k in ("id", "forward", "left", "range", "bearing_deg")}
                            for m in seen],
            })

            if not args.no_image:
                for m in seen:
                    cv2.polylines(frame, [m["corners"].astype(int)], True, (0, 255, 0), 4)
                small = cv2.resize(frame, (640, 480))       # keep Wi-Fi load low
                ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 60])
                if ok:
                    foxglove.log("/camera", CompressedImage(frame_id="camera",
                                                            data=jpg.tobytes(), format="jpeg"))

            time.sleep(max(0.0, period - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()
        server.stop()


if __name__ == "__main__":
    main()
