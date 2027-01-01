# GNSS-Robot-Sim

[![tests](https://github.com/jessikamessika/GNSS-Robot-Sim/actions/workflows/tests.yml/badge.svg)](https://github.com/jessikamessika/GNSS-Robot-Sim/actions/workflows/tests.yml)

**Can a robot tell when it doesn't know where it is, and stop before it's too late?**

I'm a survey and geospatial person learning robot localization by building it. This repo has two parts: a small robot car that localizes from printed markers at surveyed points plus a gyro, and a simulation of a sidewalk robot on a real San Francisco construction detour with noisy GNSS. Both use a Kalman filter I wrote from scratch, and both turn the filter's own uncertainty into a safety buffer.

<p align="center">
  <img src="app/public/media/picar_covered_turn.gif" width="360" alt="A small robot car drives along a printed street map with two of its markers covered, then turns at the green Larkin turn zone. A timelapse follows of its stopping position being measured with a tape and ruler."><br>
  <em>Markers covered: the car turns blind (2x speed). Then I measure where it stopped on separate straight runs (timelapse).</em>
</p>

## 1. The robot car (`demo/`)

A SunFounder PiCar-X on a Raspberry Pi 5, with an MPU-6050 gyro I wired in, driving on a printed mat.

<p align="center">
  <img src="app/public/media/picar_front.jpg" width="370" alt="Front of the PiCar-X: a small camera mounted above two round ultrasonic sensors">
  <img src="app/public/media/picar_marker_calibration.jpg" width="370" alt="Back of the PiCar-X, with its camera facing a printed ArUco marker on the wall during calibration"><br>
  <em>Front: the camera that reads the markers, above the ultrasonic sensor (a backup stop for anything closer than 15 cm). Back: calibrating against an ArUco marker.</em>
</p>

- **Predict:** dead reckoning from the commanded speed (measured 0.258 m/s, 2.7% spread over 5 runs) plus gyro heading. The car has no wheel encoders.
- **Update:** the camera detects ArUco markers at surveyed mat positions (OpenCV `solvePnP`). Each sighting becomes a position fix with its own error ellipse, fused into the filter (loosely coupled).
- **Check:** a marker only counts if its fix agrees with what the filter already expects (chi-square test on the innovation) and its spacing to the other markers matches the map. One that fails is ignored for the rest of the run. If two fail, the car stops, because then the car might be the one that's wrong.
- **Stop rule:** a safety circle (3σ of the ellipse's long axis) is checked against the no-go zone. If they touch, it stops.

**Markers are a stand-in, not markerless visual positioning.** Each marker gives the camera a known point with a measurable error, which let me build and test the filter, the safety buffer and the failure cases first. Markerless systems scan a space to build a map of its natural features, then match live camera images against that map to relocalize. This car doesn't do that yet. It's the next step, and the filter won't need to change: it accepts any position fix that comes with an error estimate. The closest I've done is mapping from the air: 3D terrain models from overlapping drone photos (RTK photogrammetry) for my thesis.

### Results (small samples, measured with rulers and tape)

| Test | Result | Runs |
|---|---|---|
| Gyro on vs off, stop position | Position error **8.3 → 1.4 cm**, heading error **18° → 1.3°** | 3 each |
| Markers covered for 0.88 m (fake tunnel), straight | Drift **4.4 cm with the gyro vs 15.4 cm without** (5% vs 18% of the blind distance) | 2 each |
| Same, true error vs the car's own safety buffer | **~0.4×** with the gyro, **1.2–1.5×** without | 2 each |
| Blind turn | **Both broke their bound** (gyro: 21 cm real error vs 12 cm buffer). A gyro can't measure distance, so wheel odometry is next | 1 each |
| Stop before the no-go zone, straight runs (Dec 20 and 23) | **10/10** stopped 5–20 cm short (measured from the camera) | 10 |
| One marker moved about 15 cm toward the no-go zone | Marker check on: rejected it, stopped **about 8 cm short**. Check off: trusted it, stopped **about 11 cm inside** the zone | 1 each |
| Camera exposure capped at 8 ms vs automatic (30 ms), dim room | **63 vs 14** marker sightings while driving. Most likely motion blur | 2 each |

The marker check has a limit: in simulation, a marker moved 8 cm was caught, but one moved 5 cm got through.

### Onboard vs over Wi-Fi

Could a laptop find the markers instead of the car? Each laptop run timed the same 300 camera frames both ways, over a phone hotspot.

| Where markers are detected | Median | p95 | No answer within 1 s |
|---|---|---|---|
| On the car | 13–21 ms | 13–22 ms | none |
| Laptop, same room, full-size frames | 39–45 ms | 67–86 ms | 0 of 600 |
| Laptop, about 8 m away through a wall, half-size frames | 128 ms (answered frames only) | over 1 s | **42 of 300 (14%)** |

So every automatic stop runs on the car. Wi-Fi only carries the phone page and the live view.

### Deployment tooling (tested on the car)

| Tool | What it does | Tested |
|---|---|---|
| `doctor.py` preflight | Checks battery, gyro, camera, clock, network and a camera check bar before the car moves. A FAIL blocks driving. | Caught 7/7 planted setup faults |
| Stale-gyro stop | Stops the motors if the gyro goes quiet for 0.25 s | Stopped in 282–310 ms with the wire pulled (wheels off the ground) |
| Watchdog | Cuts the motors if the main loop hangs for 0.5 s | 1 faked camera hang |
| Phone link stop | Stops the car if the phone page that started the drive goes silent for 1 s | 3/3 with the wheels off the ground: screen locked, app switched, Wi-Fi off. 1 floor run: rolled 35.5 cm, including my reaction time |
| Start check | Won't move until 2 markers put it within 10 cm and 15° of the start pose, at the spacing on the map | Refused to drive with a marker moved before the start (1 run). Crooked and off-mat starts: unit tests only |
| Field log | What broke, and what I changed | 29 lessons so far <!-- TODO: link once the field log is in the repo --> |

## 2. Simulation: the Broadway Tunnel detour (`api/`)

The [Broadway Tunnel south bore closure ↗](https://www.sfmta.com/traffic-impacts-chinatown-public-health-center-construction) (SFMTA, Stage 1) forces an eastbound sidewalk robot off Broadway at Larkin Street. Past that corner there is no safe way back, and the sidewalk route passes only **2.7 m** from the no-return zone.

- Scene from hand-digitized GeoJSON: the 1,280 m detour, the closed bore and the no-return zone.
- Simulated GNSS (open sky, urban canyon with correlated error, outage at Larkin) and drifting wheel odometry.
- 500 Monte Carlo runs per scenario, scored on turning at Larkin too early or too late.

**Results:** in the urban canyon, the filter cut wrong turns from about **41% (raw GNSS) to 16%**. Moving one no-go-zone vertex by ~1.7 m changed the raw-GNSS miss rate from **37% to 20%**, so map accuracy matters as much as the filter.

![Simulated robot following the Broadway Tunnel detour in Foxglove, with a GNSS outage at Larkin Street](app/public/media/SF_demo_Foxglove_02.gif)

## 3. ROS 2 replay (`ros2_ws/`)

Replays simulated runs as ROS 2 Jazzy topics (`/gnss/fix`, `/odom`) from Docker, records MCAP rosbags and views them in Foxglove through `foxglove_bridge`.

## Who wrote what

I wrote the Kalman filter, the marker position fixes and the gyro heading filter. I did the wiring and soldering, surveyed the mat, and ran every test and measurement. Claude (AI) wrote the drive loop, preflight, watchdog, stop rule, moved-marker check, phone control page, latency test and comparison script. I reviewed them and then tried to break them on the real car.

## Status and next steps

| | Status |
|---|---|
| SF scene, simulated sensors, Kalman filter, Monte Carlo scoring | Done |
| ROS 2 replay + Foxglove | Done |
| Car: marker fixes + gyro heading, stop rule, preflight, watchdog | Done, tested on the car |
| Wi-Fi vs onboard latency test | Done, first look on one phone hotspot |
| Reject a moved marker with an innovation gate | Done, tested on the car |
| Wheel odometry | Next |
| Markerless visual positioning: build a map from camera images, relocalize on it, feed those fixes to the same filter | Next |

## Repository layout

```
api/         simulation: scene (GeoJSON, loaders), sim (robot, sensors, filter, Monte Carlo), tests
demo/        car + handheld demo: pi_drive.py (drive loop), doctor.py (preflight), imu.py, heading.py,
             landmarks.py, gate.py (moved-marker check), safety.py, latency_test.py, remote.py (phone page),
             tests (test_*.py)
ros2_ws/     ROS 2 Jazzy workspace (Docker), sim_bridge replay package
app/         map viewer (in progress); public/data holds the WGS84 scene
```

## Quick start

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/). Run from the repo root.

```bash
uv sync                                  # install dependencies
uv run pytest                            # all tests
uv run python -m api.sim.run_once        # Monte Carlo table + Larkin plot
uv run python demo/handheld.py           # webcam marker demo (print demo/markers/marker_sheet.pdf at 100%)
```

<!-- TODO: add a one-line "on the car" quick start, e.g. python demo/doctor.py then python demo/pi_drive.py --mode stop -->

## Data credits

- **Closure and detour information:** [SFMTA](https://www.sfmta.com/traffic-impacts-chinatown-public-health-center-construction), Broadway Tunnel Stage 1 closure.
- **Basemap imagery** used to hand-digitize the scene: © [MapTiler](https://www.maptiler.com/copyright/) © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).

## License

Copyright (c) 2026 Jess M. Zhang

[AGPL-3.0](LICENSE). You can use, change and sell this, but if you share it, or let people use a modified version over a network, you have to offer them the full source under the same license.

- **Why AGPL:** the pallet detector in `vision/` is trained with [Ultralytics YOLO](https://www.ultralytics.com/license), which is AGPL-3.0, and so are the models it produces.
- **Earlier versions:** my code up to commit `d6d10c3` (Dec 31 2026) was released under MIT, and those copies stay MIT. The YOLO models on the `pallet-spotter` branch were always AGPL-3.0.
- **The car's libraries** aren't included here: SunFounder's `picar-x` and `robot-hat` have their own GPL licenses.
- The ROS 2 template tests in `ros2_ws/src/sim_bridge/test/` keep their Apache-2.0 headers.
