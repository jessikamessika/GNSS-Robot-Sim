"""Part 3: a still-standing predict, and the stop rule. Numpy + Shapely only.

Map frame and units as in landmarks.py (metres, x along the mat).
"""
import numpy as np
from shapely.geometry import Point, Polygon


def predict_still(kf, dt, q):
    """Predict for a handheld camera with no odometry: "I think I'm where I was, but less sure".

    kf: your KalmanFilter, state [x, y]
    dt: seconds since the last frame
    q:  m per sqrt(second). After 1 s with no markers, sigma has grown by about q.
    """
    F = np.eye(2)                  # position carries over unchanged
    u = np.zeros(2)                # no commanded motion (nobody tells us where your hands go)
    Q = q**2 * dt * np.eye(2)      # variance grows with TIME: 30 fps and 10 fps give the same
                                   # growth per second (a random walk, like a drifting benchmark)
    kf.predict(F, u, Q)


def safety_radius(P, k=3.0, floor_m=0.02):
    """Radius of the safety circle, metres: k x the 1-sigma of the ellipse's LONG axis."""
    biggest_variance = np.linalg.eigvalsh(P).max()   # eigenvalues = variances along the ellipse's axes
    return max(k * float(np.sqrt(biggest_variance)), floor_m)


def must_stop(x, P, zone_xy, k=3.0, floor_m=0.02):
    """True if the safety circle around x touches the no-go zone. Returns (stop, radius)."""
    r = safety_radius(P, k, floor_m)
    circle = Point(x[0], x[1]).buffer(r)             # same as a GIS buffer around a point
    return circle.intersects(Polygon(zone_xy)), r
