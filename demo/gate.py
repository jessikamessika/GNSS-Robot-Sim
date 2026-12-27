"""Act 3: don't trust a marker that has been moved. Numpy only.

Survey analogy: before you use a control point, you check it against what you already know.
If the residual is far bigger than your error budget, you drop the point instead of letting it
bend your whole traverse.

Three checks, before anything reaches the filters:
  1. position: does this marker put the car near where the filter already thinks it is? (NIS)
  2. spacing:  are the two backsight markers as far apart as on the map? (the check bar)
  3. heading:  does the two-marker backsight agree with the gyro?

NIS = "normalized innovation squared" = y' S^-1 y
  y = the marker's fix minus the filter's position (the innovation, or residual)
  S = how big y is allowed to be: filter doubt P + marker noise R + a small floor
If everything is honest, NIS follows a chi-square distribution: 2 numbers (x, y) = 2 degrees
of freedom, 1 number (heading) = 1. So one fixed limit works whether the car is sure or unsure.
"""
import numpy as np

from car_frame import best_pair
from heading import wrap_angle
from landmarks import fix_noise, landmark_fix

NIS_LIMIT_POS = 13.82     # chi-square, 2 dof, 99.9%: an honest marker fails 1 time in 1000
NIS_LIMIT_HEADING = 10.83 # chi-square, 1 dof, 99.9%
FLOOR_M = 0.01            # errors P and R leave out: wavy mat, camera mount angle, motors starting late
SPACING_TOL_M = 0.03      # two markers' camera spacing vs the map (still car reads +0.3 to 0.4 cm)


class MarkerGate:
    """Screens each frame's markers. A marker that fails once is ignored for the rest of the run.

    Why for the whole run: with fewer fixes the filter's doubt P grows, so the limit loosens. A
    moved marker that keeps being offered would pass in the end if we let it try again.
    """

    def __init__(self, marker_map, f_px, side_m, enabled=True):
        self.mm, self.f_px, self.side_m, self.enabled = marker_map, f_px, side_m, enabled
        self.distrusted = {}      # marker ID -> why
        self.last_nis = {}        # marker ID -> NIS in the latest frame (for the log)

    def screen(self, kf, seen, heading, sigma_angle_deg):
        """One frame's markers (car frame, known IDs only) -> (trusted ones, new rejection messages).

        Every marker is tested against the SAME prediction, before any of them updates the filter,
        so a moved marker can't drag the estimate and make an honest one look wrong.
        """
        self.last_nis, ok, news = {}, [], []
        ids = [o["id"] for o in seen]
        for o in seen:
            i = o["id"]
            y = landmark_fix(o, self.mm[i], heading) - kf.x
            R = fix_noise(o, heading, self.f_px, self.side_m, sigma_angle_deg=sigma_angle_deg)
            S = kf.P + R + np.eye(2) * FLOOR_M ** 2
            nis = float(y @ np.linalg.solve(S, y))
            self.last_nis[i] = max(nis, self.last_nis.get(i, 0.0))
            if not self.enabled:
                ok.append(o)
            elif i in self.distrusted:
                continue
            elif ids.count(i) > 1:
                news.append(self._distrust(i, "seen twice in one frame, so one is a copy"))
            elif nis > NIS_LIMIT_POS:
                # the car trusts its own position here, so the whole residual is the marker's shift
                news.append(self._distrust(i, f"looks {np.linalg.norm(y)*100:.0f} cm from its surveyed spot "
                                              f"(NIS {nis:.0f}, limit {NIS_LIMIT_POS:.1f})"))
            else:
                ok.append(o)
        # Check bar: two markers that each look fine but are the wrong distance apart can't both be
        # right. Drop the one that fits the car's position worse.
        if self.enabled and (pair := best_pair(ok)) and spacing_error(*pair, self.mm) > SPACING_TOL_M:
            bad = max(pair, key=lambda o: self.last_nis[o["id"]])
            ok.remove(bad)
            news.append(self._distrust(bad["id"], f"spacing to the other marker is "
                                                  f"{spacing_error(*pair, self.mm)*100:.0f} cm off the map"))
        return ok, news

    def backsight_ok(self, z, heading, var, r_var):
        """May this two-marker heading z (radians) update the gyro heading?"""
        if not self.enabled:
            return True
        y = float(wrap_angle(z - heading))
        return y * y / (var + r_var) <= NIS_LIMIT_HEADING

    def _distrust(self, i, why):
        self.distrusted[i] = why
        return f"REJECTED marker {i}: {why}. Ignoring it for the rest of this run."


def spacing_error(a, b, marker_map):
    """How far off the map the camera's distance between two markers is, metres (the check bar)."""
    seen = np.hypot(a["forward"] - b["forward"], a["left"] - b["left"])
    true = np.linalg.norm(np.subtract(marker_map[a["id"]], marker_map[b["id"]]))
    return float(abs(seen - true))
