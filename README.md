# GNSS-Robot-Sim

[![tests](https://github.com/jessikamessika/GNSS-Robot-Sim/actions/workflows/tests.yml/badge.svg)](https://github.com/jessikamessika/GNSS-Robot-Sim/actions/workflows/tests.yml)

**Can a sidewalk robot tell when it doesn't know where it is, and stop before it's too late?**

This project fuses noisy GNSS with odometry in a Kalman filter, then turns the filter's own uncertainty into a safety buffer. The robot stops before a no-go zone when it is unsure, instead of trusting a bad position fix. It runs in two places: a simulation of a real San Francisco construction detour, and a camera-based landmark demo that is moving onto a small robot car.

![Simulated robot following the Broadway Tunnel detour in Foxglove, with a GNSS outage at Larkin Street](app/public/media/SF_demo_Foxglove_02.gif)

## The problem

Delivery robots on city sidewalks need to know where they are to within a metre or two. In downtown streets, buildings block and reflect satellite signals, so GNSS error grows to several metres and can disappear entirely. Wheel odometry fills the gaps but drifts. A robot that misjudges its position by 3 m at the wrong corner ends up somewhere it can't come back from.

The scenario here is real: the [Broadway Tunnel south bore closure ↗](https://www.sfmta.com/traffic-impacts-chinatown-public-health-center-construction) in San Francisco (SFMTA, Stage 1). An eastbound sidewalk robot has to leave Broadway at Larkin Street and follow the official detour (Larkin → Pacific → Powell → Broadway). Past the Larkin corner there is no safe way back, and the sidewalk route passes only **2.7 m** from that no-return zone.

## What it does

### 1. Simulation: the Broadway detour (`api/`)
- Builds the scene from hand-digitized GeoJSON: the 1,280 m sidewalk detour route, the closed bore, and the no-return zone.
- Drives a robot along the route with simulated GNSS (open sky, urban canyon with correlated error, signal outage at Larkin) and drifting wheel odometry.
- Estimates position with a Kalman filter written from scratch in NumPy, and scores each run on whether the robot turns at Larkin too early or too late.
- Runs 500 Monte Carlo trials per scenario.

**Result:** in the urban canyon scenario, the filter cut wrong turns at the Larkin corner from about **41% (raw GNSS) to 16%** (500 runs).

<img src="app/public/media/step3_larkin_urban_canyon.png" width="520" alt="Larkin corner, urban canyon: raw GNSS fixes scatter by several metres while the Kalman filter stays close to the true path">

### 2. Landmark localization demo (`demo/`)
- A camera detects printed ArUco markers placed at surveyed positions on a floor mat (OpenCV, `solvePnP`).
- Each sighting becomes a position fix with its own error ellipse, which grows with distance and viewing angle.
- The same Kalman filter fuses the fixes. Between sightings, its uncertainty grows.
- A safety circle (3σ of the ellipse's long axis) is checked against the no-go band. If the circle touches it, the robot stops.
- Try it: cover the markers with your hand. With no fixes, the ellipse grows and the stop fires earlier, which is the behaviour you want when a signal is jammed.

Runs today as a handheld laptop-webcam demo. Next: on a SunFounder PiCar-X with a Raspberry Pi 5.

![Handheld demo: webcam detects marker ID 2, and the live map shows the position estimate inside the no-go band with STOP](app/public/media/Marker_demo_screenshot_20261206.png)

<!-- TODO: add a photo of the PiCar-X on the printed mat once it's built -->

### 3. ROS 2 replay (`ros2_ws/`)
- Exports simulated runs to CSV and replays them as ROS 2 Jazzy topics (`/gnss/fix`, `/odom`) from a Docker container.
- Records rosbags (MCAP) and visualizes them in Foxglove through `foxglove_bridge`.

![Foxglove: odometry speed plot and GNSS fixes on the map after the Larkin turn](app/public/media/Foxglove_after_turn_20261203_cropped.png)

## Status and next steps

| | Status |
|---|---|
| SF scene + simulated sensors | Done |
| 2-state Kalman filter + Monte Carlo scoring | Done |
| Landmark localization + stop rule (handheld) | Done |
| ROS 2 replay + Foxglove | Done |
| Filter that estimates wheel and gyro bias | In progress |
| Reject a moved (spoofed) marker with an innovation gate | Planned |
| Port to PiCar-X, measure stop error with a tape measure | Planned (Dec 2026) |

## Repository layout

```
api/
  scene/      SF scene: GeoJSON inputs, loaders, plots
  sim/        robot, sensors, scenarios, Kalman filter, Monte Carlo runner
  tests/      pytest suite for the scene, sim, and filter
app/          map viewer (in progress); public/data holds the WGS84 scene
demo/         ArUco landmark localization, safety stop, handheld demo + tests
docs/         step-by-step build notes for each phase
ros2_ws/      ROS 2 Jazzy workspace (Docker), sim_bridge replay package
```

## Quick start

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/). Run from the repo root.

```bash
uv sync                                  # install dependencies (incl. OpenCV for the camera demo)
uv run pytest                            # all tests: scene, simulation, filter, camera demo
uv run python -m api.sim.run_once        # Monte Carlo table + Larkin plot
```

Landmark demo (needs a webcam and markers printed at 100% from `demo/markers/marker_sheet.pdf`):

```bash
uv run python demo/handheld.py           # q = quit, r = reset the filter
```

## Data credits

- **Closure and detour information:** [San Francisco Municipal Transportation Agency (SFMTA)](https://www.sfmta.com/traffic-impacts-chinatown-public-health-center-construction), Broadway Tunnel Stage 1 closure.
- **Basemap imagery** used to hand-digitize the scene geometry: © [MapTiler](https://www.maptiler.com/copyright/) © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).

## License

MIT. See [LICENSE](LICENSE).
