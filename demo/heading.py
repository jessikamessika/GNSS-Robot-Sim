"""Heading (yaw) from the IMU, fused with landmark fixes. Numpy only.

Same angle convention as landmarks.py: radians, measured from the map's +x axis,
counter-clockwise positive (0 = facing +x, pi/2 = facing +y).

Survey analogy: the gyro is like turning angles with a total station from a known backsight.
Every turned angle is good, but small errors add up. A second landmark in view is a fresh
backsight: it resets the orientation.
"""
import numpy as np


def wrap_angle(a):
    """Put an angle (radians) into [-pi, pi). 350 deg -> -10 deg. Works on arrays too."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


class HeadingTracker:
    """A 1-state Kalman filter for heading.

    h:    heading estimate, radians
    var:  its variance, radians^2
    bias: gyro z reading when the car is still, rad/s (subtract it from every reading)
    q:    how fast the variance grows with time, radians^2 per second
    """

    def __init__(self, heading0=0.0, sigma0_deg=1.0, q_deg2_per_s=0.01):
        # q = 0.01 deg^2/s: Dec 19 still test (bias +0.926 deg/s, noise 0.145 deg/s, drift -0.07 deg in 57 s)
        # measured ~0.0001; rounded up 100x for vibration, temperature and turn-scale error [My read].
        self.h = float(heading0)
        self.var = np.radians(sigma0_deg) ** 2
        self.q = np.radians(1.0) ** 2 * q_deg2_per_s   # deg^2/s -> rad^2/s
        self.bias = 0.0

    def calibrate_bias(self, still_rates):
        """still_rates: gyro z readings (rad/s) taken while the car sits still."""
        self.bias = float(np.mean(still_rates))

    def predict(self, rate, dt):
        """Gyro step. rate: gyro z (rad/s, raw, bias NOT removed). dt: seconds."""
        # YOUR CODE (2 lines):
        #   heading moves by (rate - bias) * dt, then wrap it with wrap_angle
        #   variance grows by q * dt (time, not steps, like predict_still)
        self.h = wrap_angle(self.h + (rate - self.bias) * dt)
        self.var += self.q * dt

    def update(self, z, r_var):
        """Absolute heading measurement z (radians), variance r_var (radians^2)."""
        # YOUR CODE (4 lines): your Step 3 update, with every matrix shrunk to one number.
        #   H = 1, so S = var + r_var and K = var / S.
        #   The innovation y = z - h MUST go through wrap_angle (179 vs -179 deg is 2 deg, not 358).
        #   Wrap h again after adding K * y.
        y = wrap_angle(z - self.h)
        S = self.var + r_var
        K = self.var / S
        self.h = wrap_angle(self.h + K * y)
        self.var = (1 - K) * self.var

    @property
    def sigma_deg(self):
        return float(np.degrees(np.sqrt(self.var)))


def heading_from_two_markers(obs_a, obs_b, xy_a, xy_b):
    """Absolute heading from two markers seen in the SAME frame (a backsight).

    obs_a, obs_b: dicts from measure() (use "forward", "left")
    xy_a, xy_b:   their surveyed map positions
    The line a->b has one direction on the map and another seen from the robot.
    The difference between the two directions is the robot's heading.
    """
    # YOUR CODE (3 lines): direction of a->b on the map (np.arctan2(dy, dx)),
    # direction of a->b seen from the robot (np.arctan2(d_left, d_forward)),
    # heading = map direction - robot direction, wrapped.
    map_direction = np.arctan2(xy_b[1] - xy_a[1], xy_b[0] - xy_a[0])
    robot_direction = np.arctan2(obs_b["left"] - obs_a["left"], obs_b["forward"] - obs_a["forward"])
    heading = wrap_angle(map_direction - robot_direction)
    return heading


def predict_drive(kf, speed, tracker, dt, q):
    """Position predict for the car: speed from the speed calibration, heading from the IMU.

    kf:      KalmanFilter, state [x, y]
    speed:   m/s (calibrated for the motor power you command)
    tracker: HeadingTracker (already predicted to this time)
    q:       m per sqrt(second), like predict_still
    Q has two parts: q^2 * dt in every direction (speed error, wheel slip), plus
    (distance * heading sigma)^2 sideways to the direction of travel.
    """
    # YOUR CODE (~6 lines):
    #   d = distance this step; u = d * [cos h, sin h]   (same as track_2d in kalman.py)
    #   side = unit vector 90 deg LEFT of travel = [-sin h, cos h]
    #   Q = q**2 * dt * I  +  (d**2 * tracker.var) * np.outer(side, side)
    #   kf.predict(np.eye(2), u, Q)
    d = speed * dt
    u = d * np.array([np.cos(tracker.h), np.sin(tracker.h)])
    side = np.array([-np.sin(tracker.h), np.cos(tracker.h)])
    Q = q**2 * dt * np.eye(2) + (d**2 * tracker.var) * np.outer(side, side)
    kf.predict(np.eye(2), u, Q)
