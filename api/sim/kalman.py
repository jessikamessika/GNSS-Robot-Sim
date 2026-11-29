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
        # np.array always builds a NEW array (a copy), so changing self.x later won't touch
        # the caller's x0. dtype=float turns ints like [0, 0] into floats, so x += 0.5 works.
        self.x = np.array(x0, dtype=float)
        self.P = np.array(P0, dtype=float)

    def predict(self, F, u, Q):
        """Move the belief forward one time step. F: (n, n), u: (n,), Q: (n, n)."""
        self.x = F @ self.x + u
        self.P = F @ self.P @ F.T + Q

    def update(self, z, H, R):
        """Pull the belief toward a measurement z. If any value in z is NaN, do nothing."""
        if np.isfinite(z).all(): # no NaN values
            y = z - H @ self.x
            S = H @ self.P @ H.T + R
            K = self.P @ H.T @ np.linalg.inv(S)
            self.x = self.x + K @ y
            n_size = len(self.x)
            self.P = (np.eye(n_size) - K @ H) @ self.P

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
    n = len(t) # num of time steps
    I2 = np.eye(2) # use as 2D F and H
    Q = q**2 * I2 # process noise q in m, Q in m2
    R = r**2 * I2 # GNSS noise
    kf = KalmanFilter([x0, y0], p0**2 * I2) # init at real start pos of robot, ±p0 m

    # set up empty arrays
    xs = np.empty(n) # filtered easting, 1 per step
    ys = np.empty(n) # filtered northing
    Ps = np.empty((n, 2, 2)) # a 2x2 P for every step

    # how many steps per fix
    step = int(round((t_fix[1] - t_fix[0]) / dt)) # 1 Hz: (1.0-0.0)/0.1 = 10

    for k in range(n): # k = time step number
        # 4a. PREDICT: the robot moved from step k-1 to step k
        if k > 0:
            # u = dist * direction = speed * dt * direction
            u = speed[k - 1] * dt * np.array([np.cos(heading[k - 1]),
                                              np.sin(heading[k - 1])])
            kf.predict(I2, u, Q)

        # 4b. UPDATE: only if a fix belongs to this step
        if k % step == 0:            # k is a multiple of step (0, 10, 20, ...)
            i = k // step            # which fix: step 20 -> fix 2
            if i < len(t_fix):       # safety: don't read past the last fix
                z = np.array([x_fix[i], y_fix[i]])
                kf.update(z, I2, R)  # your update already skips NaN (outages)

        # 4c. STORE: what the filter believes at step k
        xs[k] = kf.x[0] # store coords in kf object's x array
        ys[k] = kf.x[1]
        Ps[k] = kf.P                 # copies the 2x2 into slot k

    return xs, ys, Ps