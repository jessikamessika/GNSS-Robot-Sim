# Phase 0, Step 3: the Kalman filter (you write it, step by step)

*Written 2026-11-29. Roles: **[C] fractional developer/architect** for structure and tests, with some **[F] robotics engineer** for the "why". Budget: **4-6 h** (plan said 5-7 h). Labels: **[Sourced]** = from a source listed at the end, **[My read]** = my interpretation or estimate, **[Ref result]** = what my private reference filter printed on a copy of your repo (commit `264de26`, your Step 2 table reproduced exactly first).*

**How this step works:** you write `api/sim/kalman.py` yourself. I give you the idea, the math, a skeleton with the function names fixed, and **12 tests** that act as the spec. I don't give you the filter code. I wrote my own version privately only to check the tests pass on a correct filter (they do, 21/21 with your 9) and fail on an empty one (12 fail), and to tell you which numbers to expect.

**Done when:**
1. `uv run pytest` shows **21 passing** (your 9 + 12 new).
2. `uv run python -m api.sim.run_once` prints the table with two new beliefs, `kf` and `kf_bias`, and saves `app/public/media/step3_larkin_urban_canyon.png`.
3. Your numbers land near the targets in Part 5 (Monte Carlo noise of about ±1.5 points is fine; if your filter matches mine exactly, the numbers match exactly).

### Time plan
| Part | What | Time [My read] |
|---|---|---|
| 0 | Read the idea (no code) | 20 min |
| 1 | One-dimensional filter by hand in a notebook | 30-45 min |
| 2 | `KalmanFilter` class: predict + update (tests part1) | 45 min |
| 3 | `track_2d`: run it along the route (tests part2), wire into `run_once` | 45-60 min |
| 4 | Read the result, find the full-route problem | 15 min |
| 5 | **Optional (2026-11-29, pending expert's reply):** `BiasKalmanFilter`: the filter learns the robot's biases (tests part3) | 1.5-2 h |
| 6 | Is the filter honest? (sets up Step 4) | 20-30 min |
| 7 | Commit + send me 3 things | 10 min |

Use 2-3 long blocks, not 30-minute bits. Parts 0-3 is a good first block, Parts 4-7 a second.

---

## Part 0. The idea (read, no code, ~20 min)

### Belief = a best guess + how sure you are
In Step 2 each belief was just a point. A Kalman filter keeps two things:
- **x**, the best guess (here: easting, northing).
- **P**, the covariance: how unsure the guess is, as a matrix. `P = [[4, 0], [0, 4]]` means "±2 m (1 sigma) east and north, errors unrelated". **P is the error ellipse.** Step 4's safety buffer is built from it, which is why this step must output P, not just a track.

### The filter repeats two moves forever
| Move | When | What happens to x | What happens to P |
|---|---|---|---|
| **Predict** | every 0.1 s, from odometry | move it by what the wheels and gyro say | **grows** (the wheels aren't perfect) |
| **Update** | when a GNSS fix arrives (and isn't NaN) | pull it toward the fix, by an amount K | **shrinks** (you learned something) |

**K (the Kalman gain)** is the whole trick. It decides how far to move toward the fix, from how unsure you are (P) versus how unsure the fix is (R):

> In 1D: **K = P / (P + R)**. If you're very unsure (P big), K → 1: jump to the fix. If the fix is junk (R big), K → 0: ignore it.

That's why the filter beats both Step 2 beliefs: DR never listens to GNSS (K = 0 always), raw GNSS never listens to the wheels (K = 1 always). The filter picks K every time from the numbers.

### The equations (matrix form, what you'll code)
**Predict** (u = the move from odometry, Q = how much uncertainty one step adds):
```
x = F @ x + u
P = F @ P @ F.T + Q
```
**Update** (z = the GNSS fix, H picks the measured parts of x out of the state, R = fix noise):
```
y = z - H @ x                 # innovation: how far the fix is from what you expected
S = H @ P @ H.T + R           # how big you expect y to be
K = P @ H.T @ inv(S)          # gain
x = x + K @ y
P = (I - K @ H) @ P
```
For Parts 2-3, F = I and H = I (2×2 identity), so these collapse to almost the 1D formula. F and H start to matter in Part 5. **[Sourced]** Same equations as Labbe ch. 6 and Welch & Bishop (Sources); letters vary between books.

### Where the numbers come from (your `sensors.py`)
- **R** = GNSS noise: `sigma_m**2` on the diagonal. Urban canyon: σ = 6 m → R = 36 I.
- **Q** = what one 0.1 s step of odometry gets wrong. From `CHEAP_ODO`: speed noise 0.05 m/s × 0.1 s = 0.005 m; 2% wheel error on a 0.15 m step = 0.003 m; 0.5° heading noise × 0.15 m ≈ 0.0013 m. Combined ≈ **0.006 m per step**, so Q ≈ 0.006² I. **[My read]**, back-of-envelope.

### Check questions (answer in your head or in the notebook; answers in Appendix A)
- **C0.1** You're at P = 4 m² and a fix comes in with R = 36 m². What's K in 1D? Roughly what fraction of the way to the fix do you move?
- **C0.2** During the 40 m outage before Larkin, which move runs and which doesn't? What happens to P?
- **C0.3** `sensors.py` makes GNSS errors last ~10 s (`tau_s=10`). The filter assumes every fix's error is fresh. Will the filter trust GNSS too much or too little? (Hold the answer; Part 4 tests it.)

---

## Part 1. One dimension, by hand (~30-45 min)

Do this in a Jupyter notebook (`jupyter` is already in your dev group): `uv run jupyter lab`, new notebook `docs/step3_scratch.ipynb`. Pure Python floats, no numpy, no robot.

**Setup:** a robot on a straight line. Start x = 0, P = 1. Each step: it drives 1.5 m (odometry says so), Q = 0.1. Every step a GNSS fix arrives with R = 4. The fixes are: `[1.2, 3.9, 4.1, 6.4, 7.0]`.

1. Write two functions, `predict(x, P, u, Q)` and `update(x, P, z, R)`, each returning the new `(x, P)`. 3-4 lines each.
2. Loop over the 5 fixes: predict, then update. Print x, P, K each step.
3. **Checkpoint:** after step 1: x ≈ 1.44, P ≈ 0.86, K ≈ 0.22. After step 5: x ≈ 7.50, P ≈ 0.65, K ≈ 0.16. P keeps falling toward about **0.58** (where what each predict adds equals what each update removes), far below R = 4: the blend is better than any single fix.
4. Change R to 400 and run again. Then R = 0.01. Write one sentence on what x does in each case.
5. Make fix 3 `float("nan")` and make `update` skip it. What happens to P at step 3?

**[My read]** Don't skip this. Every bug in Part 3 is easier to see once you've watched P settle by hand.

---

## Part 2. The `KalmanFilter` class (~45 min)

Create `api/sim/kalman.py`. Fill in every `TODO`; keep the names and signatures exactly as shown, because the tests call them.

```python
"""Kalman filters for the sidewalk robot. Written by hand, numpy only.

State for KalmanFilter (Parts 2-3): x = [easting, northing] in metres (UTM 10N).
"""
import numpy as np


class KalmanFilter:
    """A linear Kalman filter for any state size.

    x: best guess, shape (n,)
    P: covariance of the guess, shape (n, n)
    """

    def __init__(self, x0, P0):
        # TODO: store float COPIES of x0 and P0 as self.x and self.P
        # (hint: np.array(..., dtype=float) makes a copy; test_part1_inputs_are_not_modified checks this)
        raise NotImplementedError

    def predict(self, F, u, Q):
        """Move the belief forward one time step. F: (n, n), u: (n,), Q: (n, n)."""
        # TODO: the two predict equations from Part 0
        raise NotImplementedError

    def update(self, z, H, R):
        """Pull the belief toward a measurement z. If any value in z is NaN, do nothing."""
        # TODO: NaN check first (np.isfinite), then the five update equations
        raise NotImplementedError
```

Run only these tests while you work:
```bash
uv run pytest api/tests/test_kalman.py -k part1
```
(Copy the test file from Appendix B into `api/tests/test_kalman.py` first. Until `kalman.py` exists, the whole file is skipped, not failed.)

**Tips:**
- `@` is matrix multiply. `*` is element-by-element: `P * H` is a different and wrong thing.
- `np.linalg.inv(S)` for the inverse. `np.eye(n)` for I; get n from `len(self.x)`.
- `test_part1_equal_trust_meets_halfway` is Part 1 step 2 with 2D matrices. If it fails, compare against your notebook.

**Check questions** (Appendix A):
- **C2.1** Why does `update` with a NaN fix return early instead of treating NaN as zero?
- **C2.2** In `test_part1_equal_trust_meets_halfway`, P drops from 4 to 2. In words: why is the combined belief better than either the old belief or the fix?

---

## Part 3. Run it along the route: `track_2d` (~45-60 min)

Add this function to `kalman.py`, below the class:

```python
def track_2d(x0, y0, t, t_fix, x_fix, y_fix, speed, heading, dt, q, r, p0=0.1):
    """Run KalmanFilter along a whole drive.

    x0, y0:        known start (same as dead_reckon)
    t:             trajectory times (traj.t), length n
    t_fix, x_fix, y_fix: GNSS output from GnssSensor.measure (NaN = outage)
    speed, heading: odometry from Odometry.measure, length n
    q:  process noise, metres per time step (1 sigma), so Q = q**2 * I
    r:  GNSS noise, metres (1 sigma), so R = r**2 * I
    p0: start uncertainty, metres (1 sigma), so P0 = p0**2 * I

    Returns x, y (each shape (n,)) and P (shape (n, 2, 2)): the belief after each time step.
    """
    # TODO
```

**Structure of the loop** (one pass over k = 0 .. n-1):
1. **If k > 0: predict.** The move u is what `dead_reckon` adds for the step from k-1 to k:
   `u = speed[k-1] * dt * [cos(heading[k-1]), sin(heading[k-1])]`. Note the **k-1**: `dead_reckon` uses the reading at the start of the step, and `test_part2_no_fixes_equals_dead_reckoning` checks you match it exactly.
2. **If a fix belongs to step k: update.** Fixes line up with steps every `step = round((t_fix[1] - t_fix[0]) / dt)` steps (10 at 1 Hz, 1 at 10 Hz). So step k has a fix when `k % step == 0`, and it's fix number `k // step` (also check that number is `< len(t_fix)`).
3. **Store** x[0], x[1] and a copy of P (assigning into a preallocated `np.empty((n, 2, 2))` array copies automatically).

Order matters: predict, then update, then store. Fix 0 arrives at t = 0, before any predict.

```bash
uv run pytest api/tests/test_kalman.py -k part2
```

### Wire it into `run_once.py` (plumbing, I'm giving you this)
**Before** (top of the file):
```python
from api.sim.sensors import GnssSensor, Odometry, dead_reckon, hold_last
```
**After:**
```python
from api.sim.sensors import GnssSensor, Odometry, dead_reckon, hold_last
from api.sim.kalman import track_2d

# Filter tuning (see Part 4). r is set per scenario as a multiple of the GNSS sigma.
KF_2D = dict(q=0.02, r_per_sigma=2.0)
```

**Before** (end of `simulate`):
```python
    return dict(fixes=(x_fix, y_fix), gnss=(x_gnss, y_gnss), dr=(x_dr, y_dr))
```
**After:**
```python
    # Kalman belief. sigma floor of 0.1 m so the perfect scenario doesn't get r = 0.
    sigma = max(cfg["gnss"]["sigma_m"], 0.1)
    args = (traj.x[0], traj.y[0], traj.t, t_fix, x_fix, y_fix, speed, heading, robot.dt)
    x_kf, y_kf, P_kf = track_2d(*args, q=KF_2D["q"], r=KF_2D["r_per_sigma"] * sigma)
    return dict(fixes=(x_fix, y_fix), gnss=(x_gnss, y_gnss), dr=(x_dr, y_dr),
                kf=(x_kf, y_kf), P_kf=P_kf)
```

**Before** (in `monte_carlo`, the header line and the beliefs dict; the belief column gets 1 wider for `kf_bias` later):
```python
    print(f"{'scenario':<18}{'belief':<8}{'miss %':>8}{'median late (m)':>17}{'early > 5 m %':>15}")
```
```python
        late = {"gnss": [], "dr": []}
```
```python
            print(f"{name:<18}{b:<8}{100 * np.mean(v > turn.margin):>8.1f}"
```
**After:**
```python
    print(f"{'scenario':<18}{'belief':<9}{'miss %':>8}{'median late (m)':>17}{'early > 5 m %':>15}")
```
```python
        late = {"gnss": [], "dr": [], "kf": []}
```
```python
            print(f"{name:<18}{b:<9}{100 * np.mean(v > turn.margin):>8.1f}"
```

**Before** (in `plot`):
```python
    ax.scatter(*r["fixes"], s=18, color="tab:red", zorder=3, label="Raw GNSS fixes")
```
```python
    out = ROOT / "app" / "public" / "media" / f"step2_larkin_{scenario}.png"
```
**After:**
```python
    ax.scatter(*r["fixes"], s=18, color="tab:red", zorder=3, label="Raw GNSS fixes")
    ax.plot(*r["kf"], color="tab:green", lw=2, label="Kalman filter (2-state)")
```
```python
    out = ROOT / "app" / "public" / "media" / f"step3_larkin_{scenario}.png"
```

**Add** this function just above `def main():`, then call it in `main()` right after `plot(scene, robot, turn, scenario)` as `full_route(robot, scenario)`:
```python
def full_route(robot, scenario, runs=20):
    """Whole 1,280 m route: RMS position error of each belief. DR's problem is drift, so this
    is where a filter that can't learn biases gets caught out."""
    traj = robot.drive()
    rms = {"gnss": [], "dr": [], "kf": []}
    for seed in range(runs):
        r = simulate(robot, traj, scenario, seed)
        for b in rms:
            x, y = r[b]
            rms[b].append(np.sqrt(np.nanmean((x - traj.x) ** 2 + (y - traj.y) ** 2)))
    print(f"\nFull route, '{scenario}', {runs} runs: RMS position error (m)")
    for b, v in rms.items():
        print(f"  {b:<9}{np.mean(v):>7.1f}")
```

Run: `uv run python -m api.sim.run_once` (takes ~30-60 s now; the filter loop is plain Python).

---

## Part 4. Read the result and find the problem (~15 min)

### Expected Larkin rows for `kf` [Ref result, 500 runs, margin 3.28 m]
| scenario | gnss miss / early | dr miss / early | **kf miss / early** |
|---|---|---|---|
| open_sky | 0.8 / 2.0 | 1.2 / 0.0 | **0.0 / 0.0** |
| urban_canyon | 19.6 / 21.8 | 13.2 / 4.6 | **12.2 / 3.8** |
| urban_canyon_10hz | 17.0 / 28.4 | 13.2 / 4.2 | **11.6 / 2.0** |
| outage_at_larkin | 23.0 / 0.0 | 13.2 / 4.6 | **12.8 / 4.4** |

**[My read]** At Larkin the filter cuts raw-GNSS failures (late + early) from ~41% to ~16% in the urban canyon, and nearly halves the outage row. Against DR it's only a little better (17.8% → 16%).

### The full-route check [Ref result, urban_canyon, 20 runs]
| belief | RMS error over 1,280 m |
|---|---|
| raw GNSS | 8.5 m |
| dead reckoning | 164 m |
| **kf (2-state)** | **66 m** |

**This is the most useful thing in Step 3.** Over 93 s to Larkin the filter looks great. Over 14 minutes it drifts to tens of metres, worse than raw GNSS. Why: `CHEAP_ODO` has a gyro bias of 0.05°/s (1 sigma), which is ~43° of heading error after 14 min. That's a **bias**, not random jitter, and a 2-state filter can only describe it as more Q. Q = 0.02 m/step says "odometry is excellent", so K stays tiny and GNSS can't pull the belief back.

### Tuning experiment (10 min, change `KF_2D` and rerun)
1. **By the book:** `q=0.006, r_per_sigma=1.0` (the values from Part 0). Expect Larkin urban ~12.6% / 4.2% [Ref result]. Similar at Larkin, but run Part 6's check later and you'll see P is badly overconfident.
2. **Trust GNSS more:** `q=0.2, r_per_sigma=1.0`. Full route improves to ~8 m but Larkin gets worse (~17% miss / 11% early, 200 runs) [Ref result].

**Check questions** (Appendix A):
- **C4.1** Back to C0.3: why did `r_per_sigma=2` beat 1 at Larkin? (Think about how many *independent* errors arrive in 10 s.)
- **C4.2** Why can't any single (q, r) pair win both at Larkin and on the full route?

**The fix is Part 5: stop pretending the biases are noise. Put them in the state and let the filter estimate them.**

---

## Part 5. The filter learns the robot's biases (~1.5-2 h)

### New state (4 numbers)
`x = [easting, northing, k, c]`
- **k** = speed correction: true speed ≈ (1 + k) × measured speed. Wheels reading 2% fast → k ≈ 1/1.02 − 1 ≈ −0.0196.
- **c** = gyro bias rate in **rad/s**: true heading ≈ measured heading − c × t (that's how `Odometry` adds drift: `bias * traj.t`).

### Predict is no longer linear
For one step starting at time t:
```
h  = heading - c * t
dx = speed * dt * cos(h)
dy = speed * dt * sin(h)
easting  += (1 + k) * dx
northing += (1 + k) * dy
k, c unchanged (they're constants for this robot)
```
`c` sits inside `cos`, so you can't write this as `F @ x + u`. The standard fix is the **extended Kalman filter (EKF)**: move x with the exact formula above, but move P with **F = the Jacobian** (the matrix of partial derivatives of the new state with respect to the old one), evaluated at the current guess. **[Sourced]** Labbe ch. 11. The update step doesn't change at all, because GNSS still measures easting and northing directly.

**Your job, on paper first (~20 min):** F is 4×4. Rows/columns in order (easting, northing, k, c). The diagonal is all 1s. Find the four non-trivial entries:
`∂easting_new/∂k`, `∂northing_new/∂k`, `∂easting_new/∂c`, `∂northing_new/∂c`.
Write them using dx, dy, k and t. Check against Appendix A (**C5.1**) before you code.

### Skeleton (add to `kalman.py`)
```python
class BiasKalmanFilter(KalmanFilter):
    """EKF with state [easting, northing, k, c]. Reuses KalmanFilter.update unchanged."""

    def predict_odo(self, speed, heading, t, dt, q):
        """One step of odometry starting at time t. q: process noise (m per step) on
        easting and northing only; k and c get no process noise (they're constant)."""
        # TODO: 1) unpack self.x, 2) compute h, dx, dy with the CURRENT k and c,
        #       3) build F (4x4) from your C5.1 answers, 4) move self.x with the exact formula,
        #       5) self.P = F @ self.P @ F.T + Q, with Q = diag(q**2, q**2, 0, 0)
        # Build F before you change self.x (it must use the old k and c).
        raise NotImplementedError


def track_bias(x0, y0, t, t_fix, x_fix, y_fix, speed, heading, dt, q, r, p0=0.1,
               scale_sigma=0.02, gyro_sigma_dps=0.05):
    """Like track_2d, with BiasKalmanFilter.

    Start: x = [x0, y0, 0, 0];  P0 = diag(p0**2, p0**2, scale_sigma**2, radians(gyro_sigma_dps)**2)
    (k and c start at 0 with the spread the scenario uses, i.e. 'some robot from this batch').
    H = [[1, 0, 0, 0], [0, 1, 0, 0]]: GNSS sees position only.
    Predict with predict_odo(speed[k-1], heading[k-1], t[k-1], dt, q).

    Returns x, y (n,), P (n, 2, 2) = the POSITION block P[:2, :2], and
    biases (n, 2) = [k, c] after each step.
    """
    # TODO: same loop shape as track_2d
```

**Why a subclass:** `update` is identical, so you inherit it and only add `predict_odo`. That's the inheritance you already know, used for a real reason. **[My read]** Good thing to point at in an interview.

```bash
uv run pytest api/tests/test_kalman.py -k part3
```
`test_part3_learns_the_biases` gives the robot a known 2% wheel error and 0.05°/s gyro bias and checks your filter finds them (within 0.6 points and 0.015°/s) using only noisy GNSS. When that passes, the filter has "calibrated" the robot by itself.

### Wire it in
**Before:**
```python
from api.sim.kalman import track_2d

# Filter tuning (see Part 4). r is set per scenario as a multiple of the GNSS sigma.
KF_2D = dict(q=0.02, r_per_sigma=2.0)
```
**After:**
```python
from api.sim.kalman import track_2d, track_bias

# Filter tuning (see Part 4). r is set per scenario as a multiple of the GNSS sigma.
KF_2D = dict(q=0.02, r_per_sigma=2.0)
KF_BIAS = dict(q=0.006, r_per_sigma=3.0)
```
**Before** (end of `simulate`):
```python
    x_kf, y_kf, P_kf = track_2d(*args, q=KF_2D["q"], r=KF_2D["r_per_sigma"] * sigma)
    return dict(fixes=(x_fix, y_fix), gnss=(x_gnss, y_gnss), dr=(x_dr, y_dr),
                kf=(x_kf, y_kf), P_kf=P_kf)
```
**After:**
```python
    x_kf, y_kf, P_kf = track_2d(*args, q=KF_2D["q"], r=KF_2D["r_per_sigma"] * sigma)
    x_kb, y_kb, P_kb, _ = track_bias(*args, q=KF_BIAS["q"], r=KF_BIAS["r_per_sigma"] * sigma)
    return dict(fixes=(x_fix, y_fix), gnss=(x_gnss, y_gnss), dr=(x_dr, y_dr),
                kf=(x_kf, y_kf), kf_bias=(x_kb, y_kb), P_kf=P_kf, P_kf_bias=P_kb)
```
Then add `"kf_bias": []` to the `late` dict in `monte_carlo` and to the `rms` dict in `full_route`, and one line in `plot` under the green one:
```python
    ax.plot(*r["kf_bias"], color="tab:purple", lw=2, label="Kalman filter + biases")
```

### Target [Ref result]
Larkin, 500 runs:
| scenario | gnss | dr | kf | **kf_bias** |
|---|---|---|---|---|
| urban_canyon | 19.6 / 21.8 | 13.2 / 4.6 | 12.2 / 3.8 | **10.8 / 3.6** |
| outage_at_larkin | 23.0 / 0.0 | 13.2 / 4.6 | 12.8 / 4.4 | **10.8 / 4.2** |
| urban_canyon_10hz | 17.0 / 28.4 | 13.2 / 4.2 | 11.6 / 2.0 | 18.8 / 8.4 (see C5.2) |

Full route, 20 runs, RMS: raw GNSS 8.5 m, DR 164 m, kf 66 m, **kf_bias 3.7 m** (urban_canyon; outage 9.4 / 164 / 66 / **3.7**).

**Both Step 3 target rows are beaten** (urban_canyon and outage_at_larkin, against raw GNSS and DR, on both miss % and early %). **[My read]** The bigger result is the full route: 3.7 m vs 8.5 m for raw GNSS, less than half, from the same cheap sensors.

**Check question C5.2:** `kf_bias` gets *worse* at 10 Hz (18.8% / 8.4%). Using your C4.1 answer, what should `r_per_sigma` be for 10 Hz fixes? Try it (a one-off edit is fine). Expect ~12.2% / 2.2% [Ref result].

---

## Part 6. Is the filter honest? (~20-30 min, sets up Step 4)

Step 4 turns P into a safety buffer ("stay 2 sigma away from the zone"). That only works if P tells the truth. The check: at each time step, how often is the **true** position inside the filter's 95% ellipse? For an honest filter: ~95% of the time.

The test statistic (called NEES) for one step, with e = truth − estimate (2 numbers):
```
d2 = e @ inv(P) @ e        # "how many sigmas away, squared", in 2D
inside_95 = d2 < 5.991     # 5.991 = chi-square, 2 degrees of freedom, 95%
```
Write a small function in your notebook that runs ~100 Larkin seeds and returns the fraction of steps inside. (Hint: `np.einsum("ni,nij,nj->n", e, np.linalg.inv(P), e)` does all steps at once, or just loop.)

**Expected [Ref result, 200 runs, 2-state filter, Larkin approach]:** by-the-book tuning ~14%, `KF_2D` tuning ~32%, open sky ~28-65%. **Far below 95%: the filter is overconfident.** Its ellipse says ±0.5 m while the real error is metres, mostly because GNSS errors last 10 s and the filter thinks they're fresh every second.

**[My read]** This is the honest headline for Step 4: *you can't build the safety buffer straight from P*. Step 4 will either inflate P until the 95% check passes, or model the GNSS error properly. Write down your number for `kf_bias` too; that's the one Step 4 will use.

---

## Part 7. Commit and send me 3 things (~10 min)

```bash
git add api/sim/kalman.py api/sim/run_once.py api/tests/test_kalman.py app/public/media docs
git commit -m "Step 3: Kalman filter (2-state + bias EKF), tests, Larkin + full-route results"
git push
```
(You also have an uncommitted comment in `sensors.py` from the check questions; add it to this commit or a separate one.)

**Send me:**
1. The Larkin table and the full-route numbers (or "matches exactly").
2. Your Part 6 fraction for `kf` and `kf_bias`.
3. Hours spent (budget so far: ~3.5 h of 15-25 h).

Stuck for more than 20 minutes on one test? Paste me the test name and your function, and I'll point at the line without rewriting it.

### Interview lines this step gives you **[Ref result; replace with yours]**
> "A plain position Kalman filter cut wrong turns at the Larkin corner from about 41% to 16%, but over the full route it drifted 66 m, because the gyro bias isn't noise. Once the filter estimated the wheel and gyro biases itself, full-route error fell to 3.7 m, under half of raw GNSS."

> "My filter's covariance was overconfident: the truth sat inside its 95% ellipse only a third of the time, because urban GNSS errors persist. So I didn't build the safety buffer straight from it."

---

## Appendix A. Answers (don't peek before trying)

- **C0.1** K = 4 / (4 + 36) = 0.1. You move 10% of the way to the fix.
- **C0.2** Only predict runs. P grows every step, so when fixes return K is larger and the filter snaps toward GNSS faster.
- **C0.3** Too much. Ten fixes in 10 s carry roughly one independent error, but the filter counts them as ten, so it thinks it has averaged the error away.
- **C2.1** NaN means "no measurement". Treating it as 0 would pull the robot toward the origin of UTM zone 10 (the equator, ~500 km west of the central meridian). NaN propagates, so one NaN fix would also turn x and P into NaN forever.
- **C2.2** Two independent pieces of evidence, each ±2 m: their errors partly cancel. Variances combine as 1/P = 1/4 + 1/4, so P = 2.
- **C4.1** Persistent errors mean fewer independent fixes than the filter assumes. Inflating R (here 2×σ) is the cheap way to tell it "each fix is worth less than you think".
- **C4.2** At Larkin, small q (trust odometry) wins, because DR is good over 93 s. Over 14 min the gyro bias builds up and only large q (trust GNSS) keeps up. One number can't be both. The real error isn't white noise, so no white-noise Q fits it.
- **C5.1** With s = 1 + k:
  `∂easting/∂k = dx`, `∂northing/∂k = dy`,
  `∂easting/∂c = s · dy · t`, `∂northing/∂c = −s · dx · t`.
  (Since ∂cos(h)/∂c = sin(h)·t and ∂sin(h)/∂c = −cos(h)·t when h = heading − c·t.)
- **C5.2** At 10 Hz there are ~100 fixes per 10 s correlation time instead of ~10, so inflate R by about √10 more: `r_per_sigma ≈ 3 × 3.16 ≈ 9.5`. **[My read]** Rule of thumb, not a derivation.

---

## Appendix B. `api/tests/test_kalman.py` (copy as is)

```python
"""Step 3 tests: the spec your filter must meet. Run one part at a time, e.g.
    uv run pytest api/tests/test_kalman.py -k part1
"""
import numpy as np
import pytest

from api.scene.build_scene import load_scene
from api.sim.robot import Robot
from api.sim.scenarios import SCENARIOS
from api.sim.sensors import GnssSensor, Odometry, dead_reckon, hold_last

kalman = pytest.importorskip("api.sim.kalman")
SCENE = load_scene("sf")
I2 = np.eye(2)


# ---------- Part 1: the two moves (predict, update) on tiny numbers you can check by hand

def test_part1_predict_moves_by_u_and_grows_P():
    kf = kalman.KalmanFilter([0.0, 0.0], I2 * 1.0)
    kf.predict(I2, np.array([1.5, 0.0]), I2 * 0.1)
    assert np.allclose(kf.x, [1.5, 0.0])
    assert np.allclose(kf.P, I2 * 1.1)          # uncertainty only grows when you predict


def test_part1_equal_trust_meets_halfway():
    kf = kalman.KalmanFilter([0.0, 0.0], I2 * 4.0)
    kf.update(np.array([2.0, 0.0]), I2, I2 * 4.0)
    assert np.allclose(kf.x, [1.0, 0.0])        # belief and fix equally good -> halfway
    assert np.allclose(kf.P, I2 * 2.0)          # and you are more sure than either alone


def test_part1_noisy_fix_moves_you_a_little():
    kf = kalman.KalmanFilter([0.0, 0.0], I2 * 1.0)
    kf.update(np.array([10.0, 0.0]), I2, I2 * 9.0)
    assert np.allclose(kf.x, [1.0, 0.0])        # gain = 1 / (1 + 9) = 0.1


def test_part1_nan_fix_changes_nothing():
    kf = kalman.KalmanFilter([3.0, 4.0], I2 * 2.0)
    kf.update(np.array([np.nan, np.nan]), I2, I2 * 1.0)
    assert np.allclose(kf.x, [3.0, 4.0]) and np.allclose(kf.P, I2 * 2.0)


def test_part1_inputs_are_not_modified():
    x0, P0 = np.array([0.0, 0.0]), I2 * 4.0
    kf = kalman.KalmanFilter(x0, P0)
    kf.predict(I2, np.array([1.0, 1.0]), I2)
    kf.update(np.array([2.0, 2.0]), I2, I2)
    assert np.allclose(x0, 0) and np.allclose(P0, I2 * 4.0)   # copy x0 and P0 in __init__


# ---------- Part 2: run it along the route (track_2d)

def _run(traj, dt, scenario, seed, path=None):
    cfg = SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    t_fix, x_fix, y_fix = GnssSensor(**cfg["gnss"]).measure(traj, rng)
    speed, heading = Odometry(**cfg["odo"]).measure(traj, rng)
    return t_fix, x_fix, y_fix, speed, heading


def test_part2_perfect_sensors_track_truth():
    robot = Robot(SCENE["route"]); traj = robot.drive()
    t_fix, xf, yf, sp, hd = _run(traj, robot.dt, "perfect", 0)
    x, y, P = kalman.track_2d(traj.x[0], traj.y[0], traj.t, t_fix, xf, yf, sp, hd,
                              robot.dt, q=0.01, r=0.01)
    assert x.shape == traj.x.shape and P.shape == (len(traj.t), 2, 2)
    assert np.max(np.hypot(x - traj.x, y - traj.y)) < 0.2


def test_part2_no_fixes_equals_dead_reckoning():
    robot = Robot(SCENE["route"]); traj = robot.drive()
    t_fix, xf, yf, sp, hd = _run(traj, robot.dt, "urban_canyon", 1)
    xf[:], yf[:] = np.nan, np.nan               # GNSS never works
    x, y, P = kalman.track_2d(traj.x[0], traj.y[0], traj.t, t_fix, xf, yf, sp, hd,
                              robot.dt, q=0.02, r=12)
    x_dr, y_dr = dead_reckon(traj.x[0], traj.y[0], sp, hd, robot.dt)
    assert np.allclose(x, x_dr) and np.allclose(y, y_dr)
    assert np.all(np.diff(P[:, 0, 0]) > 0)     # only predicts, so P grows every step


def test_part2_P_grows_in_outage_and_shrinks_after():
    robot = Robot(SCENE["route"]); traj = robot.drive()
    t_fix, xf, yf, sp, hd = _run(traj, robot.dt, "outage_at_larkin", 2)
    # q, r big enough that P settles quickly (with tiny q it is still creeping up at 140 m)
    x, y, P = kalman.track_2d(traj.x[0], traj.y[0], traj.t, t_fix, xf, yf, sp, hd,
                              robot.dt, q=0.1, r=6)
    s = traj.speed * traj.t
    var = P[:, 0, 0] + P[:, 1, 1]
    before, end, after = (np.argmax(s >= m) for m in (99, 140, 160))
    assert var[end] > var[before]               # no fixes -> less sure
    assert var[after] < var[end]                # fixes are back -> more sure
    assert np.allclose(P, np.transpose(P, (0, 2, 1)))   # P stays symmetric


def test_part2_beats_raw_gnss_in_urban_canyon():
    robot = Robot(SCENE["route"]); traj = robot.drive()
    n = int(140 / (robot.speed_mps * robot.dt))     # first 140 m, up to Larkin
    err_kf, err_gnss = [], []
    for seed in range(20):
        t_fix, xf, yf, sp, hd = _run(traj, robot.dt, "urban_canyon", seed)
        x, y, _ = kalman.track_2d(traj.x[0], traj.y[0], traj.t, t_fix, xf, yf, sp, hd,
                                  robot.dt, q=0.02, r=12)
        xg, yg = hold_last(t_fix, xf, traj.t), hold_last(t_fix, yf, traj.t)
        err_kf.append(np.hypot(x - traj.x, y - traj.y)[:n].mean())
        err_gnss.append(np.hypot(xg - traj.x, yg - traj.y)[:n].mean())
    assert np.mean(err_kf) < 0.6 * np.mean(err_gnss)


# ---------- Part 3: learn the robot's biases (track_bias)

def _biased_odometry(traj, scale=0.02, gyro_dps=0.05):
    """A robot whose wheels read 2% fast and whose gyro drifts 0.05 deg/s (known answers)."""
    return traj.speed * (1 + scale), traj.heading + np.radians(gyro_dps) * traj.t


def test_part3_perfect_sensors_track_truth():
    robot = Robot(SCENE["route"]); traj = robot.drive()
    t_fix, xf, yf, sp, hd = _run(traj, robot.dt, "perfect", 0)
    x, y, P, b = kalman.track_bias(traj.x[0], traj.y[0], traj.t, t_fix, xf, yf, sp, hd,
                                   robot.dt, q=0.01, r=0.01)
    assert b.shape == (len(traj.t), 2)
    assert np.max(np.hypot(x - traj.x, y - traj.y)) < 0.2


def test_part3_learns_the_biases():
    robot = Robot(SCENE["route"]); traj = robot.drive()
    rng = np.random.default_rng(3)
    t_fix, xf, yf = GnssSensor(**SCENARIOS["urban_canyon"]["gnss"]).measure(traj, rng)
    sp, hd = _biased_odometry(traj)
    x, y, P, b = kalman.track_bias(traj.x[0], traj.y[0], traj.t, t_fix, xf, yf, sp, hd,
                                   robot.dt, q=0.006, r=18)
    k_end, c_end = b[-1]
    assert abs(k_end - (1 / 1.02 - 1)) < 0.006            # speed correction ~ -2%
    assert abs(np.degrees(c_end) - 0.05) < 0.015           # gyro bias ~ 0.05 deg/s


def test_part3_full_route_beats_raw_gnss():
    robot = Robot(SCENE["route"]); traj = robot.drive()
    rms_kf, rms_gnss = [], []
    for seed in range(5):
        t_fix, xf, yf, sp, hd = _run(traj, robot.dt, "urban_canyon", seed)
        x, y, _, _ = kalman.track_bias(traj.x[0], traj.y[0], traj.t, t_fix, xf, yf, sp, hd,
                                       robot.dt, q=0.006, r=18)
        xg, yg = hold_last(t_fix, xf, traj.t), hold_last(t_fix, yf, traj.t)
        rms_kf.append(np.sqrt(np.mean((x - traj.x) ** 2 + (y - traj.y) ** 2)))
        rms_gnss.append(np.sqrt(np.mean((xg - traj.x) ** 2 + (yg - traj.y) ** 2)))
    assert np.mean(rms_kf) < 0.6 * np.mean(rms_gnss)
```

---

## Sources
- Labbe, R., *Kalman and Bayesian Filters in Python* (free Jupyter book; text CC BY 4.0, code MIT). Read 2026-11-29: https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python. Best chapters for this step: `04-One-Dimensional-Kalman-Filters.ipynb` (Part 1), `06-Multivariate-Kalman-Filters.ipynb` (Parts 2-3), `08-Designing-Kalman-Filters.ipynb` (Q/R tuning, Part 4), `11-Extended-Kalman-Filters.ipynb` (Part 5). **[My read]** Skim ch. 4 before Part 1 if the 1D numbers feel abstract.
- Welch, G. & Bishop, G., "An Introduction to the Kalman Filter", UNC Chapel Hill TR 95-041. The standard short reference for the predict/update equations and the EKF. **[Unverified]** not opened today, from my training knowledge.
- Chi-square 95% value for 2 degrees of freedom (5.991) and the NEES consistency test: standard statistics, e.g. Bar-Shalom, Li & Kirubarajan, *Estimation with Applications to Tracking and Navigation* (2001). **[Unverified]** from my training knowledge.
- Your repo `~/Projects/GNSS-Robot-Sim` at commit `264de26` (read 2026-11-29): `sensors.py`, `scenarios.py`, `run_once.py`, `larkin.py`; your Step 2 table reproduced exactly before any Step 3 numbers.
- Step 2 doc and handoff: `/mnt/project-files/phase-0-step-2-robot-sensors.md`, `/mnt/project-files/phase-0-walkthrough.md`.
- All **[Ref result]** numbers: my private reference filter on a copy of your repo, 2026-11-29, Python 3.13 / numpy 2.x in my sandbox (your Mac's versions may shift the last digit).
