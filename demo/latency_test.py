"""Onboard vs over-Wi-Fi marker detection: how long until the car KNOWS what it sees?

Each camera frame is processed two ways, one after the other:
  onboard  = the Pi finds the markers itself
  offboard = the Pi JPEG-encodes the frame, sends it to the Mac over Wi-Fi, the Mac finds
             the markers and sends the answer back
Both are timed on the Pi's own clock (round trip), so the Pi and Mac clocks don't need to agree.
The car does NOT drive. No sudo needed.

Usage, one terminal on each machine (start the Pi first):
  Pi : python3 demo/latency_test.py --label ap-1m
  Mac: uv run python demo/latency_test.py --mac --pi picarx.local
Pi options: --frames 300  --hz 10  --width 640 (frame size sent to the Mac; 0 = full 1296)
            --quality 60  --onboard-only (no Mac needed)
Writes demo/runs/latency-<label>-<time>.csv and prints a summary with "cm driven blind".
"""
import argparse
import csv
import json
import socket
import struct
import time
from pathlib import Path

import cv2
import numpy as np

from markers import make_detector, camera_matrix, measure

PORT = 8766                 # 8765 is Foxglove's
SPEED_MPS = 0.258           # demo speed at POWER (T4 notes); latency x speed = distance driven blind
REPLY_TIMEOUT_S = 1.0       # longer than this = "lost": the real car's watchdog (0.5 s) would have stopped it


# ---------- tiny message format: [header length][payload length][JSON header][payload bytes] ----------

def send_msg(sock, header, payload=b""):
    h = json.dumps(header).encode()
    sock.sendall(struct.pack("!II", len(h), len(payload)) + h + payload)


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("other side closed the connection")
        buf += chunk
    return bytes(buf)


def recv_msg(sock):
    hlen, plen = struct.unpack("!II", recv_exact(sock, 8))
    header = json.loads(recv_exact(sock, hlen))
    return header, recv_exact(sock, plen)


def no_delay(sock):
    # Without this, TCP may hold small packets back ~40 ms to batch them (Nagle's algorithm),
    # which would add fake latency to the replies.
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


# ---------- Mac side: detect markers in each frame it receives, answer right away ----------

def mac(pi_host, port=PORT):
    det = make_detector()
    print(f"Connecting to {pi_host}:{port} ...")
    for attempt in range(30):                     # start order doesn't matter: retry for ~30 s
        try:
            sock = socket.create_connection((pi_host, port), timeout=5)
            break
        except OSError as e:
            if attempt == 29:
                raise SystemExit(f"Can't reach {pi_host}:{port} ({e}). Is the Pi side running? Same network?")
            time.sleep(1.0)
    sock.settimeout(None)
    no_delay(sock)
    print("Connected. Working until the Pi finishes (Ctrl+C to quit).")
    n = 0
    try:
        while True:
            try:
                hdr, jpg = recv_msg(sock)
            except ConnectionError:
                break
            if hdr.get("done"):
                break
            t = time.perf_counter()
            gray = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_GRAYSCALE)
            w, h = hdr["w"], hdr["h"]
            K = camera_matrix(hdr["f_px"], w, h)
            seen = measure(gray, det, K, hdr["side_m"])
            mac_ms = (time.perf_counter() - t) * 1000
            send_msg(sock, {"seq": hdr["seq"], "mac_ms": mac_ms,
                            "markers": [{"id": m["id"], "range": m["range"]} for m in seen]})
            n += 1
    finally:
        sock.close()
    print(f"Done: answered {n} frames.")


# ---------- Pi side: capture, time both ways, log ----------

def wait_for_mac(port=PORT):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(1)
    print(f"Waiting for the Mac on port {port}. On the Mac run:\n"
          f"  uv run python demo/latency_test.py --mac --pi picarx.local")
    conn, addr = srv.accept()
    srv.close()
    no_delay(conn)
    print(f"Mac connected from {addr[0]}")
    return conn


def ask_mac(sock, seq, gray, f_px, side_m, width, quality):
    """Send one frame, wait for its answer. Returns timings (ms) + the Mac's markers, or None if lost."""
    t0 = time.perf_counter()
    h, w = gray.shape
    if width and width < w:
        scale = width / w
        gray = cv2.resize(gray, (width, round(h * scale)), interpolation=cv2.INTER_AREA)
        f_px, (h, w) = f_px * scale, gray.shape
    ok, jpg = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, quality])
    t1 = time.perf_counter()
    send_msg(sock, {"seq": seq, "w": w, "h": h, "f_px": f_px, "side_m": side_m}, jpg.tobytes())
    deadline = t1 + REPLY_TIMEOUT_S
    while True:                                   # skip late answers to earlier frames
        left = deadline - time.perf_counter()
        if left <= 0:
            return None
        sock.settimeout(left)
        try:
            hdr, _ = recv_msg(sock)
        except socket.timeout:
            return None
        if hdr["seq"] == seq:
            break
    t2 = time.perf_counter()
    rtt = (t2 - t1) * 1000
    return {"resize_encode_ms": (t1 - t0) * 1000, "rtt_ms": rtt, "mac_ms": hdr["mac_ms"],
            "net_ms": rtt - hdr["mac_ms"], "offboard_ms": (t2 - t0) * 1000,
            "jpg_kb": len(jpg) / 1024, "markers": hdr["markers"]}


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def summary(rows, n_lost, label):
    def line(name, key):
        a = [r[key] for r in rows if r.get(key) not in ("", None)]
        if not a:
            return
        p50, p95, mx = pct(a, 50), pct(a, 95), max(a)
        print(f"  {name:<22} median {p50:6.1f} ms   p95 {p95:6.1f} ms   max {mx:6.1f} ms"
              f"   -> blind {p50 * SPEED_MPS / 10:4.1f} / {p95 * SPEED_MPS / 10:4.1f} / {mx * SPEED_MPS / 10:4.1f} cm")
    print(f"\n=== {label}: {len(rows)} frames, {n_lost} lost (no answer within {REPLY_TIMEOUT_S:.1f} s) ===")
    line("onboard (Pi detects)", "onboard_ms")
    line("offboard total", "offboard_ms")
    line("  resize + JPEG", "resize_encode_ms")
    line("  Wi-Fi round trip", "net_ms")
    line("  Mac detects", "mac_ms")
    kb = [r["jpg_kb"] for r in rows if r.get("jpg_kb") not in ("", None)]
    if kb:
        print(f"  JPEG size median {pct(kb, 50):.0f} kB per frame")
    agree = [r["same_ids"] for r in rows if r.get("same_ids") not in ("", None)]
    if agree:
        print(f"  Mac saw the same marker IDs as the Pi on {100 * np.mean(agree):.0f}% of frames")
    print(f"  (blind cm = latency x {SPEED_MPS} m/s: how far the car rolls before it knows what the camera saw)")


def pi(args):
    from pi_see_markers import open_camera, SIDE_M, F_PX, SIZE   # Pi-only import (picamera2)
    sock = None if args.onboard_only else wait_for_mac(args.port)
    cam = open_camera()
    det = make_detector()
    K = camera_matrix(F_PX, SIZE[0], SIZE[1])
    runs = Path(__file__).parent / "runs"
    runs.mkdir(exist_ok=True)
    path = runs / time.strftime(f"latency-{args.label}-%Y%m%d-%H%M%S.csv")
    cols = ["seq", "t", "n_pi", "onboard_ms", "n_mac", "same_ids", "range_diff_cm",
            "resize_encode_ms", "net_ms", "mac_ms", "offboard_ms", "jpg_kb", "lost"]
    rows, n_lost, period = [], 0, 1.0 / args.hz
    print(f"Measuring {args.frames} frames at {args.hz:g} Hz. Keep markers in view, car still.")
    try:
        with open(path, "w", newline="") as f:
            log = csv.DictWriter(f, fieldnames=cols)
            log.writeheader()
            for seq in range(args.frames):
                t_loop = time.perf_counter()
                frame = cam.capture_array()
                t0 = time.perf_counter()
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                seen = measure(gray, det, K, SIDE_M)
                row = {"seq": seq, "t": round(time.time(), 3), "n_pi": len(seen),
                       "onboard_ms": round((time.perf_counter() - t0) * 1000, 2), "lost": 0}
                if sock:
                    r = ask_mac(sock, seq, gray, F_PX, SIDE_M, args.width, args.quality)
                    if r is None:
                        n_lost += 1
                        row["lost"] = 1
                    else:
                        pi_ids = {m["id"]: m["range"] for m in seen}
                        mac_ids = {m["id"]: m["range"] for m in r["markers"]}
                        common = pi_ids.keys() & mac_ids.keys()
                        row.update({k: round(r[k], 2) for k in
                                    ("resize_encode_ms", "net_ms", "mac_ms", "offboard_ms", "jpg_kb")})
                        row.update({"n_mac": len(mac_ids), "same_ids": int(pi_ids.keys() == mac_ids.keys()),
                                    "range_diff_cm": round(max((abs(pi_ids[i] - mac_ids[i]) * 100
                                                                for i in common), default=0.0), 2)})
                log.writerow(row)
                rows.append(row)
                if seq % 50 == 49:
                    print(f"  {seq + 1} frames...")
                time.sleep(max(0.0, period - (time.perf_counter() - t_loop)))
    except KeyboardInterrupt:
        print("Stopped early.")
    finally:
        cam.stop()
        if sock:
            try:
                send_msg(sock, {"done": True})
            except OSError:
                pass
            sock.close()
    summary(rows, n_lost, args.label)
    print(f"Saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mac", action="store_true", help="run the Mac side")
    ap.add_argument("--pi", dest="pi_host", default="picarx.local", help="(Mac) the car's address")
    ap.add_argument("--label", default="test", help="(Pi) name for this condition, e.g. ap-1m")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=640, help="(Pi) width sent to the Mac; 0 = full size")
    ap.add_argument("--quality", type=int, default=60, help="(Pi) JPEG quality 1-100")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--onboard-only", action="store_true", help="(Pi) skip the Mac")
    args = ap.parse_args()
    if args.mac:
        mac(args.pi_host, args.port)
    else:
        pi(args)


if __name__ == "__main__":
    main()
