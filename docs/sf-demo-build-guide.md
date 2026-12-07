# SF demo build guide: a robot that finds itself from landmarks

*Written 2026-12-04. Role: **[F] robotics engineer**. Plan and shopping list: `/mnt/project-files/sf-demo-plan-and-priorities.md`.*
*Labels: **[Tested]** = I ran it here (OpenCV 5.1, Python 3, Linux, no webcam). **[My read]** = my interpretation or estimate. **[Unverified]** = from memory, check before relying on it.*

---

## The demo in one picture

```
 printed map of the Larkin corner (floor, ~2 m x 1.2 m)
 ┌──────────────────────────────────────────────┐
 │  [ID 2]            [ID 3]          ▓▓▓▓▓▓▓▓  │  ▓ = no-return zone
 │                                    ▓▓▓▓▓▓▓▓  │
 │   car ──►  - - - - - - - - - - - ► STOP      │
 │                                              │
 │  [ID 0]            [ID 1]                    │  [ID n] = standing marker "signs"
 └──────────────────────────────────────────────┘     at measured map coordinates
```

1. The car drives toward the zone on **dead reckoning** (commanded speed × time). Its uncertainty ellipse grows.
2. The camera sees a marker. Its map coordinates are known, so the car gets a **position fix**, like a GNSS fix. Your Kalman filter's `update` pulls the estimate back and the ellipse shrinks.
3. The car stops before the no-return zone, with a buffer sized by its uncertainty. Cover the markers with your hand and the buffer gets bigger, so it stops earlier. That's the "aha" moment for whoever is watching.

**Survey analogy, from zero:** a *resection* is when you work out where you're standing by measuring to points whose coordinates you already know. Each marker is a control point. One marker plus a known heading gives one position fix. That is what Part 2 builds.

---

## Parts and time budget [My read]

| Part | Where | Hours | Done when |
|---|---|---|---|
| 1. See markers with the webcam | Mac | 1-2 | Webcam shows "ID 3: 0.42 m, +15 deg" and the range matches your tape measure within ~2 cm |
| 2. Landmark fix (resection) | Mac | 2-3 | Your function turns one observation into a map (x, y), and the tests pass |
| 3. Handheld demo (also the fallback) | Mac | 2-3 | Hold the webcam, move it over the map: live top-down plot with your filter's ellipse, and the "STOP" warning fires at the zone |
| 4. Car: drive + odometry | Pi | 3-4 | Car drives 1 m straight and its dead-reckoned estimate is within ~10 cm |
| 5. Car: full loop + stop | Pi | 3-4 | Stops before the zone in 8 of 10 runs, with markers visible |
| 6. Video + 2-minute pitch | — | 1 | 60 s video on your phone |

Total about 12-17 h. Parts 1-3 don't need the kit, so start them while it ships.

---

## Part 1: see markers with your Mac webcam [Tested, except the webcam itself]

### Where the code lives
A new `demo/` folder in your `GNSS-Robot-Sim` repo. **Already copied there** (Dec 4), together with this guide at `docs/sf-demo-build-guide.md`. Nothing is committed yet. Backup copies are in `/mnt/project-files/sf-demo/demo/`.

| File | What it does |
|---|---|
| `markers.py` | Shared helpers: detector, simple camera model, `measure()` → ID, range, bearing |
| `make_markers.py` | Writes 8 printable markers (IDs 0-7) to `demo/markers/` |
| `make_marker_sheet.py` | Same markers as a print-ready 2-page PDF, 4 per Letter page, all 7.0 cm |
| `calibrate_focal.py` | Finds your webcam's focal length with a ruler and a wall |
| `see_markers.py` | Live webcam view with ID, range and bearing on each marker |
| `test_markers.py` | 4 tests on fake camera images, no webcam needed |
| `landmarks.py` (Part 2) | **Yours to fill in:** `landmark_fix`, `fix_noise`, `fuse_markers` |
| `test_landmarks.py` (Part 2) | 15 tests, 3 groups |
| `marker_map.json` (Part 2) | Marker map coordinates (placeholder until you measure) |

**Why I'm handing you finished code here and not in Part 2 [My read]:** vision plumbing isn't the skill you're selling, and the clock is short. The filter and the geometry (Parts 2, 3 and 5) are yours, Step 3 style.

### Setup: run on your Mac, NOT inside Docker
Docker on a Mac can't reach the webcam. Use the same `.venv` as the sim. Your venv is made by **uv**, so plain `pip` isn't available in it.

- **Easiest (uv, this block can be pasted all at once):**
  ```bash
  cd ~/Projects/GNSS-Robot-Sim
  source .venv/bin/activate
  uv pip install "opencv-python>=4.8" numpy pytest
  python -m pytest demo/test_markers.py -q
  python demo/make_markers.py
  ```
- You should see `4 passed`, then `Wrote 8 markers`.
- No `demo/markers/` folder? `make_markers.py` hasn't run successfully yet (it fails if `cv2` was missing). Rerun just `python demo/make_markers.py`, then check with `ls demo/markers`.
- If `uv` isn't found: replace the install line with `python -m pip install "opencv-python>=4.8" numpy pytest` (works only if the venv has pip).
- `>=4.8` because older OpenCV used a different marker API. Tested on 5.1.

### Print and measure
- **Easiest:** print `demo/markers/marker_sheet.pdf` (2 Letter pages, 4 markers each, every black square 7.0 cm).
  - Print at **100% / "Actual size"**, NOT "fit to page". All markers must be the same size, because the code uses one `SIDE_M` for all of them.
  - Make it yourself with `python demo/make_marker_sheet.py` (needs `uv pip install pillow` once), or use the copy I attached in the thread.
  - Cut along the light-grey lines. That keeps the white border, which the detector needs.
- **No printer yet:** show `demo/markers/marker_0.png` full screen on your phone (brightness ~50%, glare ruins detection), and measure the black square on the screen. That's `SIDE_M` until you print. `F_PX` belongs to the webcam, so it stays valid after you switch to paper.
- Alternative: print the single `marker_0.png` to `marker_7.png` files, all at the same fixed size. Aim for a black square of 5-8 cm (side length).
- **Measure one black square's side with a ruler** either way. Don't trust the printer's scaling. Every range is scaled by this number (the third test shows why: type 10 cm instead of 5 cm and every range doubles).
- Keep the "ID n" label. The detector ignores it, but you'll need it to place each marker at the right map coordinate in Part 2.
- Glue or tape them to card so they stay flat. A curled marker gives bad ranges. Matte paper beats glossy (less glare).

### Calibrate the focal length (5 min)
1. Tape one marker to a wall. Put the laptop so the webcam is exactly 0.50 m from the wall, facing it straight on.
2. In `demo/calibrate_focal.py`, set `SIDE_M` to your ruler measurement in metres (5.2 cm → `0.052`).
3. Run `python demo/calibrate_focal.py`. The first run will ask for camera permission. If no image appears, allow Terminal under System Settings > Privacy & Security > Camera, then run it again.
4. Copy the `F_PX = ...` number it prints, plus `SIDE_M`, into the top of `demo/see_markers.py`.

### See it work
Run `python demo/see_markers.py`. Move a marker around. **Check:** put it 1.00 m away (tape measure) and read the range. Within ~2-3 cm is good. Left of centre gives a positive bearing (ROS convention: x forward, y left, the same convention tf2 uses).

**Check questions** (answers under each):
- C1.1 Why does a wrong `SIDE_M` scale every range by the same factor, while a wrong `F_PX` does too?
  - *Answer:* the camera judges distance as "known size ÷ how big it looks". Tell it the marker is 6 cm when it's 5 cm and it thinks the marker must be farther: every range +20% (6/5). `F_PX` is the camera's zoom factor (pixels a 1 m object covers at 1 m), so a wrong one scales every range the same way. Survey analogy: an EDM scale error, same % on every line.
- C1.2 Range accuracy gets worse the farther away the marker is. Why? What does that mean for the `R` you'll give the filter in Part 2?
  - *Answer:* far markers look small, so a 1-pixel slip is a bigger share of their size: 2× the distance ≈ 4× the error. `R` = the Step 3 Kalman "how much do I trust this fix" matrix (`R = r² × I`); far markers get a bigger R so the filter trusts them less.
- C1.3 We skipped lens distortion correction. Where in the image would you expect the biggest errors?
  - *Answer:* edges and corners; lens distortion grows with distance from the image centre. Keep key markers near the middle.

---

## Part 2: landmark fix (resection) [Tested: tests pass against my private solution, fail on the skeleton]

*~1.5-2 h. No printer, no webcam needed. Part 1's check questions (with answers) explain the ideas this part builds on.*

### The idea, from zero
- **Resection:** you stand somewhere unknown, measure to a point whose coordinates you know, and work backwards to where you are. Each marker is a control point. `measure()` gives you the measurement: the marker is `forward` m ahead and `left` m to the left **of the camera**.
- **The catch:** "ahead" and "left" belong to the camera, not the map. If the camera faces +x on the map, "ahead" = +x. If it faces +y, "ahead" = +y and "left" = −x. So you need the **heading** (the direction the camera faces) to turn the camera's offset into a map offset.
- **Turning a vector** is one matrix, `rotation(heading)`, given in the file:
  ```
  [c  -s]   c = cos(heading), s = sin(heading)
  [s   c]   heading 90°:  (forward 1, left 0.5)  ->  map (-0.5, 1)
  ```
- Then: **camera = marker − map offset.** That's `landmark_fix`. Same as GNSS: satellite position known + range = your position.
- **Where heading comes from:** Part 3 (handheld) holds the camera aimed along the map's +x axis, so heading = 0. Part 5 (car) takes it from the filter and steering. Heading error is why `fix_noise` has an across-sight term.

### R from similar triangles (read after C1.2)
- Range comes from how big the marker looks: `range = f × S / s` (f = `F_PX`, S = `SIDE_M`, s = side in pixels).
- If s is off by σ_px pixels, the range is off by about **σ_along = range² × σ_px / (f × S)**. Twice as far = the marker looks half as big, so the same 1-pixel slip is twice the share of its size, applied to twice the distance: ×4, not ×2.
- Across the line of sight, the error is an angle error times distance: **σ_across = range × σ_angle** (radians). Surveyors know this one: a theodolite off by 1 arc-minute misses by 2.9 cm at 100 m.
- Your numbers [My calc, f = 900 px, S = 7 cm, σ_px = 0.5, σ_angle = 2°]:

  | range | σ_along | σ_across |
  |---|---|---|
  | 1 m | 0.8 cm | 3.5 cm |
  | 2 m | 3.2 cm | 7.0 cm |

- So R is an **ellipse**, long across the line of sight. Build it as `diag(σ_along², σ_across²)` in the line-of-sight frame, then turn it onto the map: `Rot @ D @ Rot.T`. The line of sight points at **heading + bearing**.

### Files
- `demo/landmarks.py`: the skeleton. Fill every `TODO`. Keep names and signatures; the tests call them. `load_marker_map` and `rotation` are given.
- `demo/test_landmarks.py`: 15 tests in 3 groups. Copy as is.
- `demo/marker_map.json`: **placeholder** coordinates. Replace with your tape-measured positions once the markers are laid out (x along the long edge, origin at one corner, metres).

### Run the tests
**Run one line at a time while you work** (each line is one group; pasting all three is harmless, it just shows all failures at once):
```bash
python -m pytest demo/test_landmarks.py -k part2a
python -m pytest demo/test_landmarks.py -k part2b
python -m pytest demo/test_landmarks.py -k part2c
```
- Run from the repo root with the venv active (`source .venv/bin/activate`), the same as Part 1.
- `part2c` imports **your** `KalmanFilter` from `api/sim/kalman.py`, unchanged.

### Tips
- `obs` is a dict: `obs["forward"]`, `obs["left"]`, `obs["range"]`, `obs["bearing_deg"]` (degrees, so `np.radians` it).
- `rotation(heading) @ v` turns v; `@` not `*`.
- `test_part2a_heading_90` failing but `heading_0` passing = rotation in the wrong direction or the minus sign in the wrong place.
- `test_part2b_ellipse_points_at_the_marker...` failing = you rotated by heading only, not heading + bearing.

### Check questions (answers in Appendix A)
- **C2.1** At 1 m, σ_across (3.5 cm) is 4× σ_along (0.8 cm). Which would improve your fixes more: a better focal calibration or a better heading? Why?
- **C2.2** `fuse_markers` skips IDs that aren't in the map instead of using them with a big R. Why? (Think about Act 3 of the demo, the moved marker.)
- **C2.3** In `test_part2c_two_markers_beat_one`, the markers are 45° left and 45° right. Would two markers in nearly the same direction help as much? (Surveyors call this "strength of figure"; GNSS calls it DOP.)

**Done when:** all 15 pass. Send me C2.1-C2.3, then I'll send the Part 3 skeleton.

## Part 3: handheld demo (Tuesday's demo, and the fallback) [Tested: 11 tests pass; simulated run stops before the zone; webcam view untested]

*Code given finished (Jess's call, Dec 6). Read the explanations; ~30 min to run, then rehearse.*

### What it shows
- Left: webcam, with markers outlined green (used) or red (unknown ID, ignored).
- Right: top-down map: mat outline, red NO-GO band, markers (green = seen this frame), your estimate (blue dot), the 95% ellipse (blue), and the safety circle (green, red when it touches the zone). Big **STOP** when it does.
- The "aha": cover the markers with your hand. No fixes → the ellipse and circle grow every second → STOP fires earlier, with the camera farther from the zone.

### Files
| File | What it does |
|---|---|
| `safety.py` | `predict_still`, `safety_radius`, `must_stop` (explained below) |
| `test_safety.py` | 11 tests: `-k part3a`, `part3b`, `part3c` |
| `handheld.py` | The live demo: camera loop + map drawing (plumbing) |
| `zone.json` | Mat size, start point, NO-GO polygon (placeholder, metres) |
| `marker_map.json` | **Overwritten with a new placeholder**: IDs 0-3 in a row at x = 1.10 m, beyond the zone, so a camera facing +x sees them |

### How `safety.py` works
- **`predict_still`:** a handheld camera has no odometry, so predict says "I'm where I was, but less sure". F = identity, u = zero, Q = q² × dt × I. Q uses **time**, not frames, so the ellipse grows at the same rate at 10 or 30 fps. Survey analogy: an unchecked benchmark you trust a little less every day.
- **`safety_radius`:** the ellipse's long axis is the worst direction. Its variance is the biggest **eigenvalue** of P (eigenvalues = the variances along the ellipse's own axes, whatever its tilt). Radius = k × √(that), with k = 3 because Step 3 showed your P is overconfident. A 2 cm floor stops it from shrinking to nothing.
- **`must_stop`:** a GIS buffer. Buffer the estimate point by the radius, and stop if the buffer intersects the zone polygon (Shapely, same as in QGIS).

### Run it
**Paste all at once:**
```bash
cd ~/Projects/GNSS-Robot-Sim
source .venv/bin/activate
python -m pytest demo/test_safety.py -q
python demo/handheld.py
```
- Expect `11 passed`, then a window. Keys: `q` quit, `r` reset the filter.
- Settings sit at the top of `handheld.py`: `SIDE_M` (0.043 phone, 0.070 printed), `F_PX`, `Q` (how fast the ellipse grows), `K_SIGMA`.
- Phone only: show ID 1 or 2 (the ones nearest the centre line).

### Tuesday setup (≤ 1.5 h)
- Tape the mat outline and a NO-GO band on a table or floor. Edit `zone.json` to match (metres, origin = one corner, x toward the markers).
- Stand markers upright at the far end, facing back toward the start. Tape-measure each centre into `marker_map.json`.
- Start with the camera at `start` in `zone.json`, facing +x. Walk it slowly toward the markers. Rehearse 3 times: once normal, once covering the markers halfway.
- Record one run on your phone as a backup.

## Parts 4-5 preview: the car
- [Unverified] SunFounder's `picarx` Python library drives the motors and steering servo, and the Pi camera is read with `picamera2`, not `cv2.VideoCapture`. I'll check both against SunFounder's current docs when your kit arrives.
- No wheel encoders, so calibrate speed like a survey chain: time how long it takes to drive 2.00 m at a fixed power, repeat 5 times, and use the mean and spread.
- Heading comes from the steering angle (bicycle model). It drifts, which is fine because it makes the marker corrections obvious.
- Stop rule: the buffer = k × σ from `P`, inflated. Step 3 showed that your `P` is overconfident (truth landed inside the 95% ellipse only 14-32% of the time). Keep the ultrasonic sensor as a hard backup stop.

---

## Talking points for SF [My read]
- "GNSS works because we know where the satellites are. Landmarks work the same way. This is that idea at tabletop scale, with my own Kalman filter."
- "The map matters: the stop decision depends on how accurately the no-go zone and the landmarks are surveyed. That's where geomatics comes in." (Your Step 2 result backs this up: moving one vertex 1.7 m changed the miss rate from 37% to 20%.)
- "Next: the same filter on real phone GNSS from the Broadway detour, then robot_localization in ROS 2 for comparison."

---

## Appendix A. Answers (don't peek before trying)
- **C2.1** At 1 m, σ_across (3.5 cm) is 4× σ_along (0.8 cm). Which would improve your fixes more: a better focal calibration or a better heading? Why?
- **C2.2** `fuse_markers` skips IDs that aren't in the map instead of using them with a big R. Why? (Think about Act 3 of the demo, the moved marker.)
- **C2.3** In `test_part2c_two_markers_beat_one`, the markers are 45° left and 45° right. Would two markers in nearly the same direction help as much? (Surveyors call this "strength of figure"; GNSS calls it DOP.)

**Done when:** all 15 pass. Send me C2.1-C2.3, then I'll send the Part 3 skeleton.

## Part 3 preview: handheld demo
Hold the laptop or webcam, with no odometry. Use a constant-position predict with `Q` so the ellipse grows between fixes. Show a live top-down matplotlib plot with the map, markers, no-return zone, estimate and ellipse. A Shapely buffer around the estimate turns red when it touches the zone. **This alone is a complete SF demo if the kit is late.**

## Parts 4-5 preview: the car
- [Unverified] SunFounder's `picarx` Python library drives the motors and steering servo, and the Pi camera is read with `picamera2`, not `cv2.VideoCapture`. I'll check both against SunFounder's current docs when your kit arrives.
- No wheel encoders, so calibrate speed like a survey chain: time how long it takes to drive 2.00 m at a fixed power, repeat 5 times, and use the mean and spread.
- Heading comes from the steering angle (bicycle model). It drifts, which is fine because it makes the marker corrections obvious.
- Stop rule: the buffer = k × σ from `P`, inflated. Step 3 showed that your `P` is overconfident (truth landed inside the 95% ellipse only 14-32% of the time). Keep the ultrasonic sensor as a hard backup stop.

---

## Talking points for SF [My read]
- "GNSS works because we know where the satellites are. Landmarks work the same way. This is that idea at tabletop scale, with my own Kalman filter."
- "The map matters: the stop decision depends on how accurately the no-go zone and the landmarks are surveyed. That's where geomatics comes in." (Your Step 2 result backs this up: moving one vertex 1.7 m changed the miss rate from 37% to 20%.)
- "Next: the same filter on real phone GNSS from the Broadway detour, then robot_localization in ROS 2 for comparison."

---

## Appendix A. Answers (don't peek before trying)
- **C1.1** `range = f × S / s`. S and f both multiply the range, so a wrong value of either scales every range by the same factor. Bonus: a wrong `SIDE_M` leaves the bearing correct (forward and left scale together), but a wrong `F_PX` also bends the bearing, because the sideways offset comes from pixels ÷ f.
- **C1.2** A far marker covers fewer pixels, so a 1-pixel slip is a bigger share of its size: range error grows with range² (see "R from similar triangles"). So R must grow with range: trust far markers less.
- **C1.3** At the edges and corners of the image. Lens distortion grows with distance from the image centre. Keep important markers near the middle, or calibrate the lens properly later with a checkerboard (`cv2.calibrateCamera`).
- **C2.1** Heading. Across-sight error is range × angle error, and at 1 m it's already 4× the range error. One degree of heading costs 1.7 cm per metre of range. Interview line: "my landmark fixes were limited by heading, not by the camera."
- **C2.2** A marker that isn't on the map has no known position, so it can't give a fix at all: any "fix" from it is invented. And a fake or moved marker is exactly the spoofing case. The rule "only trust surveyed control" is your first line of defence; the chi-square gate (Act 3) is the second, for a known ID that was moved.
- **C2.3** No. Each fix is weak across its line of sight. Two sightings from almost the same direction are weak in the same direction, so the ellipse barely shrinks there. Two sightings ~90° apart cover each other's weak direction. Same reason GNSS accuracy is better when satellites are spread across the sky (low DOP).

