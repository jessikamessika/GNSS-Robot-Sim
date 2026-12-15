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
        self.margin = route.distance(no_return)  # 2.7 m: closest approach of route to no-return zone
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
