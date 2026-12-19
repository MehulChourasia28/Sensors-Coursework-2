"""200 Hz wind-speed stream over a serial port.

The camera measures theta at ~90 Hz; the laptop wants speed at 200 Hz. In between camera
frames theta is *predicted* (not delayed-interpolated) so the stream has no added latency:

  camera frame (sensor timestamp, theta) --> Kalman filter, state [theta, dtheta/dt]
  every 5 ms: predict theta(now) --> rolling window (window_s) --> mean --> speed = f(mean)

Line format (one per tick):   f"{speed:.3f},{uncertainty:.3f}\\n"
  speed        m/s from the dashboard's calibration model (or, until calibrated, a drag-balance
               estimate with placeholder parameters), applied to the window-mean angle
  uncertainty  1-sigma m/s: standard error of the window-mean angle (corrected for the
               correlation between successive frames) propagated through the model, combined
               in quadrature with the model error (calibration RMS residual, or 50 % if estimated)
  never nan    markers lost for more than LOST_S: the last good speed is repeated and its
               uncertainty grows with the time since (HOLD_UNC_GROWTH). Before the first
               estimate after start-up nothing is sent.
"""
import math
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

try:
    import serial
except ImportError:          # pragma: no cover
    serial = None

HOLD_S = 0.04   # no new frame ARRIVING for this long (~3 frame periods) = dropout
LOST_S = 1.0    # after this long without frames the estimate is dropped and the last good value is held
HOLD_UNC_GROWTH = 0.5   # while holding, uncertainty grows by 50 % of (|speed| + 0.1 m/s) per second


class ThetaKalman:
    """Constant-velocity Kalman filter on theta (degrees), continuous white-acceleration model."""

    def __init__(self, q=2e5, r=4e-4):
        self.q, self.r = q, r          # accel spectral density (deg/s^2)^2/Hz, meas variance deg^2
        self.x = None                  # [theta, omega]
        self.P = None
        self.t = None                  # capture time of the last measurement
        self.t_arr = None              # when it arrived (capture + pipeline latency, ~30-40 ms)
        self.lat = 0.0                 # smoothed capture -> arrival latency

    def _F_Q(self, dt):
        F = np.array([[1.0, dt], [0.0, 1.0]])
        q = self.q
        Q = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        return F, Q

    def update(self, t, z):
        now = time.monotonic()
        lat = min(max(now - t, 0.0), 0.2)
        self.lat = lat if self.t_arr is None else 0.9 * self.lat + 0.1 * lat
        self.t_arr = now
        if self.x is None or t - self.t > LOST_S:
            self.x, self.P, self.t = np.array([z, 0.0]), np.diag([self.r, 1e4]), t
            return
        dt = max(t - self.t, 1e-4)
        F, Q = self._F_Q(dt)
        x, P = F @ self.x, F @ self.P @ F.T + Q
        S = P[0, 0] + self.r
        K = P[:, 0] / S
        innov = z - x[0]
        if abs(innov) > 6 * math.sqrt(S) and abs(innov) > 2.0:   # gross outlier: re-seed, don't smear it in
            self.x, self.P = np.array([z, 0.0]), np.diag([self.r, 1e4])
        else:
            self.x = x + K * innov
            self.P = P - np.outer(K, P[0, :])
        self.t = t

    def predict(self, t):
        """theta at time t (no state change). Velocity is only extrapolated for HOLD_S."""
        if self.x is None:
            return None
        dt = t - self.t
        if dt > LOST_S:
            return None
        # extrapolate across the pipeline latency (so the output is "now", not 35 ms ago) and
        # between frames; during a dropout stop extrapolating and hold
        return float(self.x[0] + self.x[1] * min(max(dt, 0.0), self.lat + HOLD_S))

    def stale(self, t):
        return self.t_arr is None or t - self.t_arr > HOLD_S


UK = ZoneInfo("Europe/London")


class StreamLog:
    """Every line sent is also written to <dir>/stream_<UK date>_<UK hour>.csv:
         uk_time,speed_ms,uncertainty_ms,source
         2026-12-10T12:50:01.235+00:00,0.983,0.492,measured
    uk_time is Europe/London (GMT/BST, with the offset); source is measured | held.
    One file per hour; files older than keep_days are deleted."""

    def __init__(self, folder, keep_days=7):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep_days = keep_days
        self.f, self.hour, self.last_flush, self.rows, self.name = None, None, 0.0, 0, None

    def _rotate(self, now_uk):
        if self.f:
            self.f.close()
        self.name = f"stream_{now_uk:%Y%m%d_%H}.csv"
        path = self.dir / self.name
        new = not path.exists()
        self.f = open(path, "a", buffering=1 << 16)
        if new:
            self.f.write("uk_time,speed_ms,uncertainty_ms,source\n")
        cutoff = time.time() - self.keep_days * 86400
        for old in self.dir.glob("stream_*.csv"):
            try:
                if old.stat().st_mtime < cutoff:
                    old.unlink()
            except OSError:
                pass

    def write(self, t_wall, line, held):
        now_uk = datetime.fromtimestamp(t_wall, UK)
        hour = (now_uk.date(), now_uk.hour)
        if hour != self.hour:
            self.hour = hour
            self._rotate(now_uk)
        self.f.write(f"{now_uk.isoformat(timespec='milliseconds')},{line},{'held' if held else 'measured'}\n")
        self.rows += 1
        if t_wall - self.last_flush > 1.0:        # on disk within ~1 s, without a write per line
            self.f.flush()
            self.last_flush = t_wall

    def close(self):
        if self.f:
            self.f.close()
            self.f = None


class SpeedStreamer:
    """speed_fn(theta_mean_deg) -> m/s or None; cal_rms_fn(speed) -> model uncertainty in m/s; window_fn() -> seconds;
    zero_fn() -> zero angle (deg) subtracted from the raw angles passed to add_measurement."""

    def __init__(self, port, baud, rate, speed_fn, cal_rms_fn, window_fn, zero_fn, log_dir=None, log_days=7):
        self.port_name, self.baud, self.rate = port, baud, rate
        self.speed_fn, self.cal_rms_fn, self.window_fn, self.zero_fn = speed_fn, cal_rms_fn, window_fn, zero_fn
        self.kf = ThetaKalman()
        self.lock = threading.Lock()
        self.meas = deque(maxlen=200 * 65)            # (t, raw theta) real camera samples
        self.out = deque()                           # (t, raw theta) predicted, at the output rate
        self.out_sum = 0.0                           # running sum of self.out values
        self._s_th, self._s_th_t = None, 0.0         # cached standard error (recomputed every 50 ms)
        self.ser = None
        self.err = None
        self.sent = 0
        self.last_line = ""
        self.tick_times = deque(maxlen=int(rate * 2))
        self.log = StreamLog(log_dir, log_days) if log_dir else None
        self.log_err = None
        self.good = None                             # (speed, uncertainty, time) of the last real estimate
        self.held = False
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="serial-200hz")

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout=1)            # finish the current tick before closing the log
        if self.log:
            self.log.close()
        if self.ser:
            self.ser.close()

    # -- input (camera thread)
    def add_measurement(self, t, raw_deg):
        with self.lock:
            if raw_deg is None or math.isnan(raw_deg):
                return
            self.kf.update(t, raw_deg)
            self.meas.append((t, raw_deg))

    # -- serial
    def _open(self):
        if serial is None:
            self.err = "pyserial not installed"
            return
        try:
            self.ser = serial.Serial(self.port_name, self.baud, write_timeout=0.02)
            self.err = None
        except Exception as e:      # missing device, permission, busy
            self.ser, self.err = None, str(e)

    def _write(self, line):
        if self.ser is None:
            return
        try:
            self.ser.write(line.encode())
            self.sent += 1
        except Exception as e:      # unplugged / timeout: reopen later
            self.err = str(e)
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None

    # -- estimate
    def _sigma_theta_mean(self, t):
        """Standard error of the mean raw angle over the window, from the real camera samples."""
        win = self.window_fn()
        vals = []
        for tt, v in reversed(self.meas):           # newest first; stop at the window start
            if tt < t - win:
                break
            vals.append(v)
        n = len(vals)
        if n < 3:
            return None
        a = np.asarray(vals)
        sd = float(a.std(ddof=1))
        d = a - a.mean()
        den = float((d * d).sum())
        rho = float((d[1:] * d[:-1]).sum() / den) if den > 0 else 0.0
        rho = min(max(rho, 0.0), 0.99)
        n_eff = max(1.0, n * (1 - rho) / (1 + rho))
        return sd / math.sqrt(n_eff)

    def compute(self, t):
        """(speed, uncertainty, theta_rel_mean) at time t, or None values when unavailable."""
        with self.lock:
            th = self.kf.predict(t)
            if th is None:
                self.out.clear()
                self.out_sum = 0.0
                return None, None, None
            if not self.kf.stale(t):          # dropout: don't fill the window with guesses
                self.out.append((t, th))
                self.out_sum += th
            win = self.window_fn()
            while self.out and self.out[0][0] < t - win:
                self.out_sum -= self.out.popleft()[1]
            if not self.out:
                self.out_sum = 0.0
                return None, None, None
            mean_raw = self.out_sum / len(self.out)
            if t - self._s_th_t > 0.05:
                self._s_th, self._s_th_t = self._sigma_theta_mean(t), t
            s_th = self._s_th
        theta = mean_raw - self.zero_fn()
        v = self.speed_fn(theta)
        if v is None:
            return None, None, theta
        if s_th is None:
            return v, None, theta
        a = abs(theta)
        hi, lo = self.speed_fn(a + s_th), self.speed_fn(max(a - s_th, 0.0))
        s_v = abs(hi - lo) / 2 if hi is not None and lo is not None else float("nan")
        s_v = math.hypot(s_v, self.cal_rms_fn(v) or 0.0)
        return v, s_v, theta

    def _run(self):
        period = 1.0 / self.rate
        next_t = time.monotonic()
        last_try = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            if now < next_t:
                time.sleep(min(next_t - now, period))
                continue
            if now - next_t > 0.1:          # fell far behind (e.g. system stall): resync, don't burst
                next_t = now
            next_t += period
            if self.ser is None and now - last_try > 2.0:
                last_try = now
                self._open()
            try:
                v, s, _ = self.compute(now)
            except Exception as e:             # never let one bad tick kill the stream
                v = s = None
                if self.err != f"compute: {e}":
                    print("serial stream compute error:", e)
                self.err = f"compute: {e}"
            ok = lambda x: x is not None and math.isfinite(x)
            if ok(v):
                if not ok(s):                   # too few frames for a standard error yet
                    s = self.good[1] if self.good else 0.0
                self.good = (v, s, now)
                self.held = False
            elif self.good:                     # markers lost: hold the last good speed and say
                gv, gs, gt = self.good          # it is getting stale via a growing uncertainty
                v, s = gv, gs + HOLD_UNC_GROWTH * (abs(gv) + 0.1) * (now - gt)
                self.held = True
            else:                               # nothing measured since start: send nothing
                continue
            line = f"{v:.3f},{s:.3f}\n"
            if self.log:
                try:
                    self.log.write(time.time(), line[:-1], self.held)
                except Exception as e:      # a full disk must not stop the stream
                    if self.log_err != str(e):
                        print("stream log error:", e)
                    self.log_err = str(e)
            self.last_line = line.strip()
            self.tick_times.append(now)
            self._write(line)

    def status(self):
        tt = self.tick_times
        rate = (len(tt) - 1) / (tt[-1] - tt[0]) if len(tt) > 2 and tt[-1] > tt[0] else 0.0
        return {"port": self.port_name, "baud": self.baud, "open": self.ser is not None, "error": self.err,
                "rate_hz": round(rate, 1), "lines_sent": self.sent, "last": self.last_line,
                "meas_age_s": None if self.kf.t is None else round(time.monotonic() - self.kf.t, 3),
                "n_meas": len(self.meas), "holding": self.held,
                "log_file": self.log.name if self.log else None, "log_rows": self.log.rows if self.log else 0,
                "log_error": self.log_err}
