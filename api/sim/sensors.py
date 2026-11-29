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
        # array shape (n,2): n GNSS fixes, 2 columns (east error, north error)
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
