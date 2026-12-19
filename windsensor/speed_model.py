"""Calibrated angle -> wind speed model (fitted to tunnel ground truth; see tools/calibrate_ground_truth.py).

Used identically offline (fitting) and live (app.py), so the calibration is exactly what runs.

1. Equilibrium angle. The pendulum swings about the angle the wind sets; its motion follows
       theta'' + 2 zeta w0 theta' + w0^2 (theta - theta_eq) = 0
   so the equilibrium is   theta_eq = theta + A1 theta' + A2 theta''   (A1 = 2 zeta / w0, A2 = 1 / w0^2).
   theta, theta', theta'' come from a quadratic fitted to the last `sg_s` seconds of camera angles
   (causal: only past frames), evaluated at the newest frame.
2. Average theta_eq over the last `window_s` seconds (the 200 Hz stream averages its own predictions).
3. speed = monotone piecewise-linear function of u = sqrt(tan(theta_eq_mean - zero - offset)).
"""
import math
from collections import deque

import numpy as np


class ViewCorrection:
    """Undo the camera's horizontal foreshortening of the swing, using the fixed arm length.

    If the camera does not look exactly square-on to the swing plane, horizontal offsets are
    squashed by a factor k:  dx = s L k sin(theta),  dy = s L cos(theta).  Since L never changes,
        dy^2 + (1/k^2) dx^2 = (s L)^2      for every frame,
    a linear least-squares fit in (A = 1/k^2, B = (sL)^2) gives k from the video alone, and the
    true angle is atan2(dx / k, dy).  k differs per camera placement (0.948 run 2, 0.983 run 3) and
    without it a calibration does not transfer between placements.

    The sums decay slowly (so a moved camera is re-learnt) and k is only re-estimated once the
    pendulum has swung far enough to make it observable; until then the saved k is used."""

    MIN_WIDE = 300        # frames with |angle| > 20 deg needed before k is trusted
    HALF_LIFE = 20000     # frames (~6 min at 60 fps)

    def __init__(self, k=1.0):
        self.k = float(k) if k else 1.0
        self.reset_sums()

    def reset_sums(self):
        self.s = np.zeros(5)      # sum dx^4, dx^2, dx^2 dy^2, dy^2, n   (normal equations)
        self.wide = 0.0
        self.learnt = False

    def update(self, dx, dy):
        """Feed one frame's pivot->bottom vector (px); returns the corrected angle in degrees."""
        if dy > 0:
            x2, y2 = dx * dx, dy * dy
            gate_ok = True
            if self.learnt:                       # reject mis-tracks: arm length must be consistent
                L = math.sqrt(y2 + x2 / (self.k * self.k))
                gate_ok = abs(L / self.L0 - 1.0) < 0.05
            if gate_ok:
                d = 0.5 ** (1.0 / self.HALF_LIFE)
                self.s = self.s * d + np.array([x2 * x2, x2, x2 * y2, y2, 1.0])
                self.wide = self.wide * d + (abs(math.degrees(math.atan2(dx, dy))) > 20.0)
                if self.wide >= self.MIN_WIDE and int(self.s[4]) % 30 == 0:
                    self._solve()
        return math.degrees(math.atan2(dx / self.k, dy))

    def _solve(self):
        sxx, sx, sxy, sy, n = self.s
        # minimise sum (y2 + A x2 - B)^2  ->  [sxx -sx; -sx n] [A B]' = [-sxy; sy]
        det = sxx * n - sx * sx
        if det <= 0:
            return
        A = (-sxy * n + sx * sy) / det
        B = (sxx * sy - sx * sxy) / det
        if A > 0 and B > 0:
            k = 1.0 / math.sqrt(A)
            if 0.80 < k < 1.10:
                self.k, self.L0, self.learnt = k, math.sqrt(B), True


class EquilibriumAngle:
    """Causal per-frame estimate of the equilibrium angle (degrees)."""

    def __init__(self, A1, A2, sg_s):
        self.A1, self.A2, self.sg_s = A1, A2, sg_s
        self.buf = deque()

    def reset(self):
        self.buf.clear()

    def update(self, t, theta):
        """Add a camera angle at time t (s); return theta_eq for this frame (or theta while warming up)."""
        self.buf.append((t, theta))
        while self.buf and self.buf[0][0] < t - self.sg_s:
            self.buf.popleft()
        if len(self.buf) < 5:
            return theta
        ts = np.fromiter((b[0] for b in self.buf), float) - t          # <= 0, newest at 0
        th = np.fromiter((b[1] for b in self.buf), float)
        c2, c1, c0 = np.polyfit(ts, th, 2)                              # theta ~ c0 + c1 t + c2 t^2
        return float(c0 + self.A1 * c1 + self.A2 * 2.0 * c2)


def speed(params, theta_rel):
    """Calibrated speed (m/s) for a window-mean equilibrium angle relative to the zero (degrees)."""
    x = theta_rel - params["offset_deg"]
    if x <= 0:
        return 0.0
    u = math.sqrt(math.tan(math.radians(min(x, 80.0))))
    knots, vals = params["knots_u"], params["vals"]
    if u <= knots[-1]:
        return float(np.interp(u, knots, vals))
    slope = (vals[-1] - vals[-2]) / (knots[-1] - knots[-2])           # beyond the calibrated range: extrapolate
    return float(vals[-1] + slope * (u - knots[-1]))
