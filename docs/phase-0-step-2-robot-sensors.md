# Phase 0, Step 2: robot + fake GNSS and odometry (step by step)

*Written 2026-11-28. Role: **[C] fractional developer/architect**. Budget: **2-3 h** (planned 3-4 h; the code below is already written and test-run on your real route). Labels: **[Sourced]** = from a page or file in Sources, **[My read]** = my interpretation or estimate, **[Sim result]** = what the code printed when I ran it on a copy of your Step 1 inputs.*

**Done when:** `uv run python -m api.sim.run_once` prints a results table and saves `app/public/media/step2_larkin_urban_canyon.png`; `uv run pytest` shows 9 passing (your 4 + 5 new).

---

## 0. The one idea behind this step (read this first, 3 min)

A robot never knows where it is. It has **beliefs** built from sensors. This step builds the two simplest beliefs and shows that each fails at Larkin in its own way:

| Belief | How it works | How it fails |
|---|---|---|
| **Raw GNSS** | "I'm where my last fix said." | Jumpy. A noisy fix can say "you're at the corner" too early, or a stale/missing fix says it too late. |
| **Dead reckoning (DR)** | "Start where I started, add up wheel speed × heading every 0.1 s." | Smooth, but error only grows. A wheel that reads 2% slow puts you ~2.8 m behind after 139 m. |

**The test:** the robot turns south the moment it **believes** it reached the Larkin corner. If it is really more than **2.7 m** past the corner by then (your Step 1 key number), it counts as a **miss**.

Step 3 (Kalman filter) blends the two so each covers the other's weakness. This step creates the "before" picture that Step 3 has to beat. **[My read]** That before/after is the core slide of the whole project.

### Simplification you should know about (and can say in an interview)
In Step 2 the robot drives perfectly ("on rails") and we only ask *when would it have turned*. For the Monte Carlo, the rails go **straight on along Broadway past the corner** (`straight_on_path`), because a robot that hasn't decided to turn yet keeps going straight. The robot steering on its own belief (closed loop) comes in Step 4. **[My read]** This is a standard first cut: measure the estimator before you let it drive.

---

## 1. Design decisions (already made; change only if you disagree)

| Decision | Choice | Why |
|---|---|---|
| Speed | **1.5 m/s** | **[Sourced]** Starship's delivery robot max speed is listed as 6 km/h (1.67 m/s) by Wevolver; a bit under max is realistic on a busy sidewalk **[My read]**. |
| Time step | **0.1 s** | Fine enough for 10 Hz GNSS; 1,280 m route = 8,500 steps, fast in numpy. |
| Smoothing | `route.simplify(0.5)`: **87 → 45 vertices**, max 0.48 m from your line **[Sim result]** | Removes curb-ramp micro-vertices so heading doesn't twitch. Your original line stays the **truth path**. |
| GNSS noise | Gaussian per axis, optional **time-correlated** errors (`tau_s`) | Real GNSS errors (multipath near buildings) persist for seconds. Pure random noise would make 10 Hz look magically better because errors would average out. **[My read]**, standard modelling choice (first-order Gauss-Markov). |
| Odometry | Each run draws its own wheel-scale error and gyro bias | Like a different robot on a different day. Fixed bias would make DR always early or always late, which hides the risk. |
| Seeds | Run *i* uses seed *i* | Every chart can be recreated exactly (rule from the walkthrough). |
| Lateness measured along Broadway | Signed distance along the approach direction | Projecting onto the whole route snaps points past the corner back onto it (I hit this bug while testing). |

### Scenario numbers [My read unless noted]
| Scenario | GNSS σ per axis | Rate | Correlation | Outage | Odometry |
|---|---|---|---|---|---|
| `perfect` | 0 | 10 Hz | none | none | perfect |
| `open_sky` | 2.5 m | 1 Hz | none | none | 1% wheel, 0.02°/s gyro |
| `urban_canyon` | 6 m | 1 Hz | 10 s | none | 2% wheel, 0.05°/s gyro |
| `urban_canyon_10hz` | 6 m | 10 Hz | 10 s | none | same |
| `outage_at_larkin` | 6 m | 1 Hz | 10 s | 100-140 m along the route (the 40 m before the corner) | same |

- **open_sky σ:** **[Unverified]** GPS.gov states phone GPS is typically accurate to within about 4.9 m (95%) under open sky; I could not open the page today (redirect), so treat this as from memory. 4.9 m at 95% in 2D is about σ = 2 m per axis; I used 2.5 m to be a little conservative.
- **urban σ = 6 m, τ = 10 s, odometry 1-2%:** **[My read]** plausible starting guesses, not measured. Your Phase 1 logger on the real SF walk is what will replace them. That's a strong interview line: "the sim's urban numbers were guesses; Phase 1 measured them."

---

## 2. Part A: create the files with Claude Code (~20 min)

1. Download this doc into the repo so Claude Code can read it: save it as `~/Projects/GNSS-Robot-Sim/docs/phase-0-step-2.md`. **[My read]** Keep `docs/` committed; it shows your process when the repo goes public. (If you'd rather not, add `docs/` to `.gitignore`.)
2. In Terminal: `cd ~/Projects/GNSS-Robot-Sim && git pull && claude`
3. Paste **Prompt 1**:

> **Prompt 1**
> Read docs/phase-0-step-2.md, Part B. Create these six files with exactly the code shown there, no changes: api/sim/robot.py, api/sim/sensors.py, api/sim/larkin.py, api/sim/scenarios.py, api/sim/run_once.py, api/tests/test_sim.py. Don't edit any other file. Then run `uv run pytest` and `uv run python -m api.sim.run_once`, and show me the full output of both. Don't commit.

**What to check in Claude Code's output:** 9 tests pass; a table like the one in Part C appears. Your numbers should match mine exactly (same inputs, same seeds). If they differ slightly, a library version may differ; tell me the table.

**If you want to type one file yourself** for practice (good ROI for Python-for-robotics), make it `sensors.py`. It's the file interviewers will ask about.

---

## 3. Part B: the code

### `api/sim/robot.py`: the robot drives the route
```python
"""A robot that drives the detour at a constant speed.

Two copies of the route:
- truth_path: your digitized sidewalk route, untouched. All errors are measured against it
  (and it is the Phase 1 truth path).
- steer_path: a simplified copy (Douglas-Peucker, 0.5 m) that the robot actually drives.
  It drops the tiny curb-ramp vertices so heading doesn't twitch, and never strays
  more than ~0.5 m from truth_path.
"""
from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString


@dataclass
class Trajectory:
    """What really happened, one row per time step (UTM metres, radians)."""
    t: np.ndarray        # seconds
    x: np.ndarray        # easting
    y: np.ndarray        # northing
    heading: np.ndarray  # radians, 0 = east, counter-clockwise positive
    speed: np.ndarray    # m/s


class Robot:
    def __init__(self, route: LineString, speed_mps: float = 1.5, dt: float = 0.1,
                 smooth_m: float = 0.5):
        self.truth_path = route
        self.steer_path = route.simplify(smooth_m)
        self.speed_mps = speed_mps
        self.dt = dt

    def drive(self) -> Trajectory:
        """Follow steer_path from start to end at constant speed."""
        path = self.steer_path
        n = int(path.length / (self.speed_mps * self.dt)) + 1
        t = np.arange(n) * self.dt
        s = np.minimum(t * self.speed_mps, path.length)    # distance driven so far
        pts = [path.interpolate(d) for d in s]
        x = np.array([p.x for p in pts])
        y = np.array([p.y for p in pts])
        # Heading = direction of the steer_path segment the robot is on.
        ahead = [path.interpolate(min(d + 0.01, path.length)) for d in s]
        heading = np.arctan2([a.y for a in ahead] - y, [a.x for a in ahead] - x)
        heading[-1] = heading[-2]
        speed = np.full(n, self.speed_mps)
        return Trajectory(t, x, y, heading, speed)
```

### `api/sim/sensors.py`: fake GNSS, fake odometry, two beliefs
```python
"""Fake sensors. Every random number comes from the rng you pass in, so runs repeat exactly."""
import numpy as np

from api.sim.robot import Trajectory


class GnssSensor:
    """Noisy position fixes at rate_hz, nothing (NaN) during outages.

    sigma_m: 1-sigma horizontal error per axis (m).
    tau_s:   how long errors persist (first-order Gauss-Markov). None = fresh noise
             every fix. Real GNSS errors (multipath, atmosphere) drift slowly, so
             white noise would make 10 Hz look better than it really is.
    outages_m: list of (start, end) along-track distances (m) with no fix,
             e.g. under a bridge or in a tunnel.
    """

    def __init__(self, sigma_m=3.0, rate_hz=1.0, tau_s=None, outages_m=()):
        self.sigma_m = sigma_m
        self.rate_hz = rate_hz
        self.tau_s = tau_s
        self.outages_m = outages_m

    def measure(self, traj: Trajectory, rng: np.random.Generator):
        """Return (t_fix, x_fix, y_fix). Outage fixes are NaN, so arrays line up in time."""
        step = int(round(1 / (self.rate_hz * (traj.t[1] - traj.t[0]))))
        idx = np.arange(0, len(traj.t), step)
        t = traj.t[idx]
        err = self._errors(len(idx), 1 / self.rate_hz, rng)
        x = traj.x[idx] + err[:, 0]
        y = traj.y[idx] + err[:, 1]
        s = traj.speed[idx] * t  # distance driven at each fix
        for start, end in self.outages_m:
            out = (s >= start) & (s <= end)
            x[out] = np.nan
            y[out] = np.nan
        return t, x, y

    def _errors(self, n, dt, rng):
        white = rng.normal(0.0, self.sigma_m, size=(n, 2))
        if self.tau_s is None:
            return white
        # Gauss-Markov: e[k] = a*e[k-1] + noise, scaled so the spread stays sigma_m.
        a = np.exp(-dt / self.tau_s)
        err = np.empty((n, 2))
        err[0] = white[0]
        for k in range(1, n):
            err[k] = a * err[k - 1] + np.sqrt(1 - a**2) * white[k]
        return err


class Odometry:
    """Wheel speed + gyro heading, every time step.

    Each run draws its own calibration errors (like a different robot on a different day):
    speed_scale_sigma: 1-sigma wheel-size error, e.g. 0.02 = typically reads 2% fast or slow.
    heading_drift_dps: 1-sigma gyro bias in degrees per second (heading error grows with time).
    speed_noise, heading_noise_deg: small random jitter on every reading.
    """

    def __init__(self, speed_scale_sigma=0.0, heading_drift_dps=0.0, speed_noise=0.0,
                 heading_noise_deg=0.0):
        self.speed_scale_sigma = speed_scale_sigma
        self.heading_drift_dps = heading_drift_dps
        self.speed_noise = speed_noise
        self.heading_noise_deg = heading_noise_deg

    def measure(self, traj: Trajectory, rng: np.random.Generator):
        n = len(traj.t)
        scale = rng.normal(0, self.speed_scale_sigma)   # this run's wheel error
        bias = rng.normal(0, self.heading_drift_dps)    # this run's gyro bias
        speed = traj.speed * (1 + scale) + rng.normal(0, self.speed_noise, n)
        drift = np.radians(bias) * traj.t
        noise = np.radians(rng.normal(0, self.heading_noise_deg, n))
        return speed, traj.heading + drift + noise


def dead_reckon(x0, y0, speed, heading, dt):
    """Integrate odometry from a known start. No GNSS at all, so error only grows."""
    x = x0 + np.concatenate([[0], np.cumsum(speed[:-1] * np.cos(heading[:-1]) * dt)])
    y = y0 + np.concatenate([[0], np.cumsum(speed[:-1] * np.sin(heading[:-1]) * dt)])
    return x, y


def hold_last(t_fix, v_fix, t):
    """Value of the most recent good fix at each time in t (NaN fixes are skipped)."""
    good = np.isfinite(v_fix)
    t_good, v_good = t_fix[good], v_fix[good]
    idx = np.searchsorted(t_good, t, side="right") - 1
    return np.where(idx >= 0, v_good[np.maximum(idx, 0)], np.nan)
```

### `api/sim/larkin.py`: the corner, the margin, and "did it make the turn?"
```python
"""The Larkin turn: where it is, how much room there is, and did the robot make it.

Along-track error here is measured along Broadway (the approach to the corner), as a
signed distance: negative = before the corner, positive = past it. Projecting onto the
whole route instead gets messy right at the corner, where a point past the corner
"snaps" back onto it.
"""
import numpy as np
from shapely.geometry import LineString
from shapely.ops import nearest_points, substring


class LarkinTurn:
    def __init__(self, route, no_return, approach_m=20.0):
        corner, _ = nearest_points(route, no_return)
        s = route.project(corner)
        before = route.interpolate(s - approach_m)
        u = np.array([corner.x - before.x, corner.y - before.y])
        self.s_turn = s                         # along the route (m), ~139 m
        self.corner = np.array([corner.x, corner.y])
        self.u = u / np.linalg.norm(u)          # unit vector pointing east along Broadway
        self.margin = route.distance(no_return)  # 2.7 m, the step 1 key number
        self.route = route

    def straight_on_path(self, past_m=40.0):
        """The route up to the corner, then straight on along Broadway for past_m metres.
        This is the path a robot drives until it DECIDES to turn, so its sensors keep
        reporting 'still going east' instead of quietly following the truth around the corner."""
        before = substring(self.route, 0, self.s_turn)
        end = self.corner + past_m * self.u
        return LineString(list(before.coords) + [tuple(end)])

    def along(self, x, y):
        """Signed distance past the corner, measured along Broadway (m)."""
        return (x - self.corner[0]) * self.u[0] + (y - self.corner[1]) * self.u[1]

    def lateness(self, t, x_true, y_true, x_belief, y_belief, speed):
        """The robot turns the moment it BELIEVES it reached the corner.
        Return how far past the corner it really is then (m). Negative = turned early.
        inf = it never believed it got there."""
        t_true = t[np.argmax(self.along(x_true, y_true) >= 0)]
        reached = np.nonzero(self.along(x_belief, y_belief) >= 0)[0]
        if len(reached) == 0:
            return np.inf
        return (t[reached[0]] - t_true) * speed
```

### `api/sim/scenarios.py`: named presets (the "toggles")
```python
"""Named presets. Every number is a starting guess; see the step 2 doc for where each comes from."""

GOOD_ODO = dict(speed_scale_sigma=0.01, heading_drift_dps=0.02, speed_noise=0.05,
                heading_noise_deg=0.5)
CHEAP_ODO = dict(speed_scale_sigma=0.02, heading_drift_dps=0.05, speed_noise=0.05,
                 heading_noise_deg=0.5)

SCENARIOS = {
    # Sanity check: everything should land exactly on the corner.
    "perfect": dict(gnss=dict(sigma_m=0.0, rate_hz=10), odo=dict()),
    # Phone-grade GNSS, clear sky.
    "open_sky": dict(gnss=dict(sigma_m=2.5, rate_hz=1), odo=GOOD_ODO),
    # Tall buildings: bigger errors that persist ~10 s (multipath).
    "urban_canyon": dict(gnss=dict(sigma_m=6.0, rate_hz=1, tau_s=10.0), odo=CHEAP_ODO),
    # Same, at 10 Hz: does a faster receiver help when errors persist?
    "urban_canyon_10hz": dict(gnss=dict(sigma_m=6.0, rate_hz=10, tau_s=10.0), odo=CHEAP_ODO),
    # No fixes for the 40 m before the Larkin corner (~100-140 m along the route).
    "outage_at_larkin": dict(
        gnss=dict(sigma_m=6.0, rate_hz=1, tau_s=10.0, outages_m=[(100, 140)]), odo=CHEAP_ODO),
}
```

### `api/sim/run_once.py`: one plot + the Monte Carlo table
```python
"""Step 2: drive the route, fake the sensors, look at the Larkin turn.

Run from the repo root:
    uv run python -m api.sim.run_once                  # plot + Monte Carlo table
    uv run python -m api.sim.run_once outage_at_larkin # plot a different scenario
"""
import sys

import matplotlib.pyplot as plt
import numpy as np

from api.scene.build_scene import load_scene
from api.scene.cities import ROOT
from api.sim.larkin import LarkinTurn
from api.sim.robot import Robot
from api.sim.scenarios import SCENARIOS
from api.sim.sensors import GnssSensor, Odometry, dead_reckon, hold_last


def simulate(robot, traj, scenario, seed):
    """One run: GNSS fixes, odometry, and the two position beliefs we have so far."""
    rng = np.random.default_rng(seed)
    cfg = SCENARIOS[scenario]
    t_fix, x_fix, y_fix = GnssSensor(**cfg["gnss"]).measure(traj, rng)
    speed, heading = Odometry(**cfg["odo"]).measure(traj, rng)
    x_dr, y_dr = dead_reckon(traj.x[0], traj.y[0], speed, heading, robot.dt)
    # Raw-GNSS belief: keep believing the last fix until the next one arrives.
    x_gnss, y_gnss = hold_last(t_fix, x_fix, traj.t), hold_last(t_fix, y_fix, traj.t)
    return dict(fixes=(x_fix, y_fix), gnss=(x_gnss, y_gnss), dr=(x_dr, y_dr))


def monte_carlo(turn, runs=500):
    # Only the Larkin turn matters, so drive the "straight on" path: the route up to the
    # corner, then straight along Broadway. Also ~8x faster than the whole route.
    robot = Robot(turn.straight_on_path())
    traj = robot.drive()
    print(f"\nLarkin corner at {turn.s_turn:.0f} m along the route; "
          f"room for error: {turn.margin:.1f} m; {runs} runs per scenario")
    print(f"{'scenario':<18}{'belief':<8}{'miss %':>8}{'median late (m)':>17}{'early > 5 m %':>15}")
    for name in SCENARIOS:
        late = {"gnss": [], "dr": []}
        for seed in range(runs):
            r = simulate(robot, traj, name, seed)
            for b in late:
                late[b].append(turn.lateness(traj.t, traj.x, traj.y, *r[b], robot.speed_mps))
        for b, v in late.items():
            v = np.array(v)
            print(f"{name:<18}{b:<8}{100 * np.mean(v > turn.margin):>8.1f}"
                  f"{np.median(v):>17.2f}{100 * np.mean(v < -5):>15.1f}")


def plot(scene, robot, turn, scenario, seed=0):
    traj = robot.drive()
    r = simulate(robot, traj, scenario, seed)
    cx, cy = turn.corner
    fig, ax = plt.subplots(figsize=(8, 8))
    x, y = scene["no_return"].exterior.xy
    ax.fill(x, y, color="tab:orange", alpha=0.35, label="No-return zone")
    ax.plot(*robot.truth_path.xy, color="black", lw=2, label="Truth path (your route)")
    ax.plot(*r["dr"], color="tab:blue", lw=1.5, label="Dead reckoning (odometry only)")
    ax.scatter(*r["fixes"], s=18, color="tab:red", zorder=3, label="Raw GNSS fixes")
    ax.plot(cx, cy, "k*", ms=14, zorder=4, label="Larkin turn point")
    ax.set_xlim(cx - 60, cx + 40)
    ax.set_ylim(cy - 60, cy + 40)
    ax.set_aspect("equal")
    ax.set_title(f"Larkin turn, scenario '{scenario}', seed {seed}")
    ax.set_xlabel("Easting (m), EPSG:32610")
    ax.set_ylabel("Northing (m)")
    ax.legend(loc="lower left")
    out = ROOT / "app" / "public" / "media" / f"step2_larkin_{scenario}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


def main():
    scenario = sys.argv[1] if len(sys.argv) > 1 else "urban_canyon"
    scene = load_scene("sf")
    robot = Robot(scene["route"])
    turn = LarkinTurn(scene["route"], scene["no_return"])
    print(f"Route {robot.truth_path.length:,.0f} m, {robot.truth_path.length / robot.speed_mps / 60:.1f} min "
          f"at {robot.speed_mps} m/s; smoothing: {len(robot.truth_path.coords)} -> "
          f"{len(robot.steer_path.coords)} vertices")
    plot(scene, robot, turn, scenario)
    monte_carlo(turn)


if __name__ == "__main__":
    main()
```

### `api/tests/test_sim.py`: five checks
```python
import numpy as np

from api.scene.build_scene import load_scene
from api.sim.larkin import LarkinTurn
from api.sim.robot import Robot
from api.sim.sensors import GnssSensor, Odometry, dead_reckon

SCENE = load_scene("sf")


def test_smoothing_stays_within_half_a_metre():
    robot = Robot(SCENE["route"], smooth_m=0.5)
    assert robot.truth_path.hausdorff_distance(robot.steer_path) <= 0.5 + 1e-6


def test_perfect_sensors_reproduce_truth():
    robot = Robot(SCENE["route"])
    traj = robot.drive()
    rng = np.random.default_rng(0)
    t, x, y = GnssSensor(sigma_m=0.0, rate_hz=10).measure(traj, rng)
    assert np.allclose(x, traj.x) and np.allclose(y, traj.y)
    speed, heading = Odometry().measure(traj, rng)
    x_dr, y_dr = dead_reckon(traj.x[0], traj.y[0], speed, heading, robot.dt)
    # Euler integration cuts each corner by < 1 time step (0.15 m), so allow 0.2 m.
    assert np.max(np.hypot(x_dr - traj.x, y_dr - traj.y)) < 0.2


def test_rate_and_outage():
    traj = Robot(SCENE["route"]).drive()
    rng = np.random.default_rng(0)
    t, x, _ = GnssSensor(rate_hz=1, outages_m=[(100, 140)]).measure(traj, rng)
    assert np.allclose(np.diff(t), 1.0)
    driven = traj.speed[0] * t
    assert np.all(np.isnan(x[(driven >= 100) & (driven <= 140)]))
    assert np.all(np.isfinite(x[driven < 100]))


def test_same_seed_same_result():
    traj = Robot(SCENE["route"]).drive()
    a = GnssSensor(sigma_m=5, tau_s=10).measure(traj, np.random.default_rng(42))
    b = GnssSensor(sigma_m=5, tau_s=10).measure(traj, np.random.default_rng(42))
    assert np.array_equal(a[1], b[1])


def test_larkin_corner_and_margin():
    turn = LarkinTurn(SCENE["route"], SCENE["no_return"])
    assert 130 < turn.s_turn < 150       # ~139 m along the route
    assert 2.0 < turn.margin < 3.5       # the 2.7 m key number from step 1
    assert turn.u[0] > 0.9               # Broadway runs roughly east here
```

---

## 4. Part C: run it and read the result (~30 min)

```bash
uv run python -m api.sim.run_once                     # urban_canyon plot + table (~2 s)
uv run python -m api.sim.run_once outage_at_larkin    # same table, outage plot
uv run python -m api.sim.run_once open_sky
uv run pytest
```

### What I got [Sim result, 500 runs per scenario]
```
Larkin corner at 139 m along the route; room for error: 2.7 m; 500 runs per scenario
scenario          belief    miss %  median late (m)  early > 5 m %
perfect           gnss         0.0             0.00            0.0
perfect           dr           0.0             0.00            0.0
open_sky          gnss         3.2            -0.75            2.8
open_sky          dr           4.4             0.00            0.0
urban_canyon      gnss        24.2            -0.75           23.8
urban_canyon      dr          19.0             0.00            3.2
urban_canyon_10hz gnss        20.2            -1.50           26.2
urban_canyon_10hz dr          19.8             0.00            3.2
outage_at_larkin  gnss        30.0             2.25            0.0
outage_at_larkin  dr          19.0             0.00            3.2
```
- **miss %** = runs where the robot turned more than 2.7 m past the corner (would enter the no-return zone).
- **median late** = typical lateness; negative = turned early.
- **early > 5 m %** = turned at least 5 m too soon (cuts into the crosswalk or the building corner; a different failure).

### How to read it [My read]
1. **`perfect` = 0 / 0.** The plumbing works. Always check this row first.
2. **Raw GNSS in the urban canyon misses 1 in 4 times, and turns 5 m+ early another 1 in 4.** Half the runs go wrong one way or the other. That's the headline problem.
3. **10 Hz barely helps (24% → 20%).** Because the errors persist ~10 s, ten fixes a second are ten copies of the same mistake. This is a real, non-obvious finding, and it's exactly why the correlated-noise option exists. Good interview material.
4. **The outage flips GNSS from early to late** (median +2.25 m). With no fix, the robot keeps believing an old position, so it turns late. 30% miss.
5. **DR misses ~19% with a 2% wheel error.** Sanity check you can do by hand: 2% × 139 m = 2.8 m spread, and missing needs > 2.7 m late, so about 1 run in 6 (~17%). The sim agrees.
6. **DR doesn't care about the outage** (19% either way). GNSS fails at the corner; DR fails slowly everywhere. They fail **differently**, which is exactly why fusing them (Step 3) should beat both.

### Look at the plot
`app/public/media/step2_larkin_urban_canyon.png`: black = truth, red dots = raw fixes, blue = dead reckoning, star = turn point, orange = no-return zone. In the outage plot you'll see the gap in red dots right before the corner.

---

## 5. Part D: commit (~5 min)
```bash
git add api/sim api/tests/test_sim.py app/public/media docs
git commit -m "Step 2: robot, fake GNSS/odometry, Larkin turn check"
git push
```

---

## 6. One thing I noticed in your Step 1 data (decide before Step 4)

**[Sim result]** Your no-return polygon starts about 2-3 m **north** of the south-sidewalk line and angles away from it. A robot that misses the turn and keeps going **straight along the south sidewalk** never touches the polygon (I checked: still 2-10 m away over the next 80 m). The handoff defined the zone as "roadway + south sidewalk", so I think the sidewalk part didn't make it into the drawing.

- It **doesn't matter for Step 2**: lateness is measured against the 2.7 m number, not the polygon.
- It **does matter in Step 4**, when the robot steers itself and we test "did it enter the polygon?".
- **My recommendation:** in QGIS, extend the polygon's south edge to cover the south sidewalk east of the Larkin crosswalk (~10 min), re-export, rerun `build_scene`. The 2.7 m number may change slightly; the code reads it from the data, so nothing else needs editing. **[Unverified]** whether there is a continuous south sidewalk from Larkin to the portal; imagery will tell you.

---

## 7. Send me after this step
1. The table (or "matches exactly").
2. Your call on the polygon (extend it or leave it).
3. Hours spent, so I can update the budget.

Then Step 3: the Kalman filter, which gets its own thread and doc (5-7 h, the highest-ROI step).

---

## Sources
- Robot speed: Wevolver spec sheet, Starship Technologies robot, "Maximum speed | 6 km/h" (read 2026-11-28; third-party, may describe an older model): https://www.wevolver.com/specs/starship-technologies-starship-robot
- Phone GPS accuracy (≈4.9 m, 95%, open sky): GPS.gov accuracy page, https://www.gps.gov/systems/gps/performance/accuracy/ **[Unverified]**, could not be opened today (redirect); from my training knowledge.
- Shapely `simplify` (Douglas-Peucker), `substring`, `nearest_points`: https://shapely.readthedocs.io/
- Your Step 1 inputs and code: `~/Projects/GNSS-Robot-Sim` (read 2026-11-28, commit `a06ea2c`), and `/mnt/project-files/phase-0-step-1-sf-scene.md`
- Plan, time budget and step list: `/mnt/project-files/phase-0-walkthrough.md`
- Gauss-Markov error model and Kalman background (Step 3 prep): Labbe, *Kalman and Bayesian Filters in Python*, https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python **[Unverified]** not re-checked today
