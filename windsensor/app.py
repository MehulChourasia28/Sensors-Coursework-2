#!/usr/bin/env python3
"""Wind-tunnel pendulum tracker: live Pi HQ Camera feed + orange-marker tracking.

Two orange markers are tracked on every frame:
  * top marker    - fixed to the frame; the reference point (and, by default, the pivot)
  * bottom marker - on the pendulum; moves as the wind deflects it

Deflection angle theta = angle of (pivot -> bottom marker) from its no-wind rest angle.
Wind speed is estimated from theta using either a calibration fit or a drag-balance model:
    tan(theta) = F_drag / (m g) = 0.5 rho Cd A v^2 / (m g)   =>   v = k * sqrt(tan(theta))

Run from the repository root:
      python3 -m windsensor.app   -> http://<pi-ip>:8000
      python3 -m windsensor.app --host 127.0.0.1 --size 1280x960 --fps 30 [--hflip] [--vflip]
"""
import argparse
import csv
import io
import json
import math
import os
import re
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, render_template, request, send_file
from libcamera import Transform
from libcamera import controls as lc
from picamera2 import MappedArray, Picamera2

from windsensor import autoteach, speed_model
from windsensor.detector import DEFAULT_MODEL, MarkerDetector
from windsensor.recorder import Recorder
from windsensor.serial_out import SpeedStreamer

BASE = Path(__file__).resolve().parent.parent      # repository root: config.json, logs, snapshots, recordings
SNAP_DIR = BASE / "snapshots"
LOG_DIR = BASE / "logs"
CFG_PATH = BASE / "config.json"
for d in (SNAP_DIR, LOG_DIR):
    d.mkdir(exist_ok=True)
G = 9.81

# --------------------------------------------------------------------------- config

DEFAULT_CFG = {
    # --- detection (see detector.py)
    "sensitivity": 3.0,        # colour-distance threshold, in model standard deviations
    "min_area": 150,           # px at full resolution
    "normalize": True,         # auto-levels: cancels glass haze / tint / exposure drift
    "adapt": False,            # colour model follows slow lighting changes (off: it drifted towards the pale top disc / background)
    "adapt_rate": 0.02,
    "max_swing_deg": 60,
    "color_model": None,       # learned {h_mu, h_sd, c_mu, c_sd}; None = default orange
    "anchor": None,            # locked rig geometry (set when zeroing)
    "rig_profile": None,       # marker spacing / sizes / colours of the locked rig (saved automatically)
    "exposure_ev": 0.0,        # camera exposure compensation, kept across restarts
    "auto_exposure": True,     # adjust exposure so the markers are not clipped / too dark
    "view": "normal",          # normal | mask | detector
    "zero_deg": 0.0,           # raw angle at no wind
    "pivot_offset": None,      # [dx, dy] px from top marker to the real pivot; None = top marker
    "window_s": 2.0,           # averaging window
    "deadband_deg": 0.02,      # |theta| below this reads as 0 m/s (sqrt model amplifies noise near 0)
    "model": "sqrt",           # sqrt | power | interp | physics | gt_fit
    "view_k": 1.0,             # camera foreshortening of the swing (speed_model.ViewCorrection), learnt live
    "gt_fit": None,            # calibration fitted to tunnel ground truth (tools/calibrate_ground_truth.py)
    "physics": {"mass_kg": None, "area_m2": None, "cd": 1.2, "rho": 1.225},
    "calib": [],               # [{deg, speed, std, n, t}]
    "overlay": True,
}


class Config:
    def __init__(self):
        self.lock = threading.Lock()
        self.data = json.loads(json.dumps(DEFAULT_CFG))
        if CFG_PATH.exists():
            try:
                saved = json.loads(CFG_PATH.read_text())
                self.data.update({k: v for k, v in saved.items() if k in DEFAULT_CFG})
            except Exception as e:
                print("config.json ignored:", e)
        self.fit = fit_model(self.data)

    def __getitem__(self, k):
        return self.data[k]

    def update(self, changes):
        with self.lock:
            self.data.update(changes)
            self.fit = fit_model(self.data)
            CFG_PATH.write_text(json.dumps(self.data, indent=2))


# --------------------------------------------------------------------------- speed models

def _s(deg):
    """sqrt(tan|theta|) - the drag-balance shape."""
    return math.sqrt(math.tan(math.radians(min(abs(deg), 89.0))))


def fit_model(cfg):
    """Return {ok, desc, f(deg)->m/s, r2, ...} for the configured model."""
    pts = [(abs(p["deg"]), p["speed"]) for p in cfg["calib"]]
    model = cfg["model"]
    f, desc, params = None, "", {}

    if model == "physics":
        p = cfg["physics"]
        try:
            m, a, cd, rho = (float(p[k]) for k in ("mass_kg", "area_m2", "cd", "rho"))
            if min(m, a, cd, rho) <= 0:
                raise ValueError
            k = math.sqrt(2 * m * G / (rho * cd * a))
            f = lambda d, k=k: k * _s(d)
            desc, params = f"v = {k:.3g}·√tanθ  (from m, A, Cd, ρ)", {"k": k}
        except (TypeError, ValueError, KeyError):
            desc = "Enter mass, area, Cd and air density"
    elif model == "sqrt":
        num = sum(v * _s(d) for d, v in pts)
        den = sum(_s(d) ** 2 for d, v in pts)
        if den > 0:
            k = num / den
            f = lambda d, k=k: k * _s(d)
            desc, params = f"v = {k:.3g}·√tanθ", {"k": k}
        else:
            desc = "Needs ≥1 calibration point with θ ≠ 0"
    elif model == "power":
        good = [(d, v) for d, v in pts if d > 0 and v > 0]
        if len(good) >= 2 and len({d for d, _ in good}) >= 2:
            x = np.log([math.tan(math.radians(d)) for d, _ in good])
            y = np.log([v for _, v in good])
            b, loga = np.polyfit(x, y, 1)
            a = math.exp(loga)
            f = lambda d, a=a, b=b: a * math.tan(math.radians(min(abs(d), 89.0))) ** b if d else 0.0
            desc, params = f"v = {a:.3g}·(tanθ)^{b:.3f}", {"a": a, "b": b}
        else:
            desc = "Needs ≥2 calibration points at different angles"
    elif model == "interp":
        pp = sorted({d: v for d, v in [(0.0, 0.0)] + pts}.items())
        if len(pp) >= 2:
            xs, ys = [p[0] for p in pp], [p[1] for p in pp]

            def f(d, xs=xs, ys=ys):
                d = abs(d)
                if d <= xs[-1]:
                    return float(np.interp(d, xs, ys))
                slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])  # linear extrapolation
                return ys[-1] + slope * (d - xs[-1])
            desc = f"Piecewise-linear through {len(pp)} points (incl. 0,0)"
        else:
            desc = "Needs ≥1 calibration point"

    if model == "gt_fit":
        gp = cfg.get("gt_fit")
        if gp:
            f = lambda d, gp=gp: speed_model.speed(gp, d)
            desc = (f"Fitted to tunnel ground truth: {gp.get('segments')}-segment curve on the equilibrium angle, "
                    f"{gp.get('window_s')} s window, cross-validated RMSE {gp.get('rms')} m/s")
            params = {k: gp[k] for k in ("offset_deg", "A1", "A2", "rms") if k in gp}
        else:
            desc = "No ground-truth calibration loaded (run tools/calibrate_ground_truth.py)"

    rms = 0.0   # calibration residual (m/s), added to the streamed uncertainty
    if f and len(pts) >= 3:
        res = [v - f(d) for d, v in pts]
        dof = max(1, len(pts) - {"sqrt": 1, "power": 2}.get(model, 0))
        rms = math.sqrt(sum(r * r for r in res) / dof) if model != "interp" else 0.0
    if model == "gt_fit" and f:
        rms = float(cfg["gt_fit"].get("rms", 0.0))     # measured (cross-validated) calibration error
    r2 = None
    if f and len(pts) >= 2 and model != "gt_fit":
        ys = np.array([v for _, v in pts])
        pred = np.array([f(d) for d, _ in pts])
        ss_tot = float(((ys - ys.mean()) ** 2).sum())
        if ss_tot > 0:
            r2 = 1 - float(((ys - pred) ** 2).sum()) / ss_tot
    return {"ok": f is not None, "f": f, "desc": desc, "params": params, "r2": r2, "model": model, "rms": rms}


def fit_public(fit):
    out = {k: v for k, v in fit.items() if k != "f"}
    if fit["f"]:  # sampled curve for the calibration chart
        hi = max([abs(p["deg"]) for p in cfg["calib"]] + [abs(tracker.mean or 0), 5]) * 1.25
        out["curve"] = [[round(d, 3), round(fit["f"](d), 4)] for d in np.linspace(0, hi, 60)]
    return out


# --------------------------------------------------------------------------- tracking

class Tracker:
    def __init__(self):
        self.lock = threading.Lock()
        self.hist = deque(maxlen=100 * 65)  # (t, raw) - enough for the max 60 s window at up to 100 fps
        self.latest = {"ok": False}
        self.mean = None
        self.frames = 0
        self.found = deque(maxlen=90)
        self.log_file = None
        self.log_writer = None
        self.log_info = None
        self.det = MarkerDetector(cfg.data, anchor=cfg["anchor"])
        self.det.set_profile(cfg["rig_profile"])      # after a restart: only re-lock onto this rig
        self._profile_saved_for = None
        self.info = {}
        self.view = speed_model.ViewCorrection(cfg["view_k"])   # corrects the angle for the camera's view
        self._k_saved = self.view.k

    # -- detection (delegated to the robust detector)
    def detect(self, bgr):
        self.det.want_mask = cfg["view"] == "mask"     # only build the colour mask when it is shown
        return self.det.detect(bgr)

    def clear_window(self):
        """Raw angles depend on the pivot, so drop history when it changes."""
        with self.lock:
            self.hist.clear()

    def pivot(self, top):
        off = cfg["pivot_offset"] or [0, 0]
        return top[0] + off[0], top[1] + off[1]

    # -- per-frame
    def process(self, bgr, t_mono=None):
        t = time.time()
        pts, mask, info = self.detect(bgr)
        rig = self.det.rig
        if rig is not None and rig.learned and getattr(rig, "good_run", 0) >= 60 and self._profile_saved_for is not rig:
            prof = self.det.rig_profile()             # tracked well for ~1 s: remember this rig
            if prof:
                self._profile_saved_for = rig
                threading.Thread(target=cfg.update, args=({"rig_profile": prof, "anchor": self.det.anchor_public()},),
                                 daemon=True).start()
        self.info = info
        rec = {"t": t, "ok": pts is not None, "blobs": info.get("candidates", 0),
               "locked": info.get("locked", False), "top_seen": info.get("top_seen", False),
               "conf": info.get("conf"), "relax": info.get("relax"), "state": info.get("state")}
        if pts:
            top, bot = pts
            px, py = self.pivot(top)
            raw = self.view.update(bot[0] - px, bot[1] - py)     # true swing angle, +ve = bottom moves right
            if abs(self.view.k - self._k_saved) > 0.002:              # remember the camera's view for next time
                self._k_saved = self.view.k
                threading.Thread(target=cfg.update, args=({"view_k": round(self.view.k, 4)},), daemon=True).start()
            rec.update(top=[round(top[0], 2), round(top[1], 2)], bot=[round(bot[0], 2), round(bot[1], 2)],
                       pivot=[round(px, 2), round(py, 2)], raw=raw, theta=raw - cfg["zero_deg"],
                       areas=[top[2], bot[2]])
            # calibrated model: use the pendulum's equilibrium angle (swing removed), as in the fit
            gp = cfg["gt_fit"] if cfg["model"] == "gt_fit" else None
            if gp:
                key = (gp["A1"], gp["A2"], gp["sg_s"])
                if getattr(self, "_eq_key", None) != key:
                    self.eq, self._eq_key = speed_model.EquilibriumAngle(*key), key
                rec["theta_eq"] = self.eq.update(t_mono if t_mono is not None else time.monotonic(), raw)
        with self.lock:
            self.frames += 1
            self.found.append(rec["ok"])
            # store the RAW angle so re-zeroing applies instantly to the whole window
            self.hist.append((t, rec.get("theta_eq", rec.get("raw", math.nan))))
            win, t_min = [], t - cfg["window_s"]
            for hh in reversed(self.hist):
                if hh[0] < t_min:
                    break
                if not math.isnan(hh[1]):
                    win.append(hh[1])
            if win:
                raw = np.array(win)
                raw_mean = float(raw.mean())
                self.mean = raw_mean - cfg["zero_deg"]
                rec.update(mean=self.mean, std=float(raw.std()), n=len(win), raw_mean=raw_mean)
            else:
                self.mean = None
            f, _est = speed_function()
            if f and self.mean is not None:
                db = cfg["deadband_deg"]
                spd = lambda d: 0.0 if abs(d) < db else max(0.0, f(d))
                rec["speed_is_estimate"] = _est
                rec["speed"] = spd(self.mean)
                rec["in_deadband"] = abs(self.mean) < db
                if rec["ok"]:
                    rec["speed_inst"] = spd(rec["theta"])
            rec["detect_rate"] = sum(self.found) / len(self.found)
            self.latest = rec
        if streamer is not None and rec.get("locked"):   # only confirmed (locked) readings reach the laptop;
            # one-off detections while acquiring are usually background junk
            streamer.add_measurement(t_mono if t_mono is not None else time.monotonic(),
                                     rec.get("theta_eq", rec.get("raw")))
        with self.lock:
            if self.log_writer:
                self._log_row(rec)
        return rec, mask

    # -- overlay drawn into the video frame itself (so it is in sync with the image)
    def draw(self, bgr, rec, mask):
        h, w = bgr.shape[:2]
        if cfg["view"] == "detector":          # what the colour classifier sees (auto-levelled)
            bgr[:] = self.det.normalise(bgr)
        elif cfg["view"] == "mask":
            mfull = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            dim = cv2.convertScaleAbs(bgr, alpha=0.25)
            cv2.copyTo(bgr, mfull, dim)   # keep detected pixels, dim the rest
            bgr[:] = dim
        if not cfg["overlay"]:
            return
        cyan, white, red = (255, 230, 0), (255, 255, 255), (60, 60, 230)
        if rec["ok"]:
            top, bot, piv = (tuple(int(round(v)) for v in rec[k]) for k in ("top", "bot", "pivot"))
            L = math.dist(piv, bot)
            z = math.radians(cfg["zero_deg"])
            rest = (int(piv[0] + L * math.sin(z)), int(piv[1] + L * math.cos(z)))
            # dashed rest line
            for i in range(0, 40, 2):
                a = (int(piv[0] + (rest[0] - piv[0]) * i / 40), int(piv[1] + (rest[1] - piv[1]) * i / 40))
                b = (int(piv[0] + (rest[0] - piv[0]) * (i + 1) / 40), int(piv[1] + (rest[1] - piv[1]) * (i + 1) / 40))
                cv2.line(bgr, a, b, white, 1, cv2.LINE_AA)
            cv2.line(bgr, piv, bot, cyan, 2, cv2.LINE_AA)
            for p, seen in ((top, rec.get("top_seen", True)), (bot, True)):
                if seen:
                    cv2.circle(bgr, p, 14, cyan, 2, cv2.LINE_AA)
                else:   # top marker hidden -> using the locked anchor position
                    for k in range(0, 360, 30):
                        cv2.ellipse(bgr, p, (14, 14), 0, k, k + 15, cyan, 2, cv2.LINE_AA)
                cv2.drawMarker(bgr, p, cyan, cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)
            if cfg["pivot_offset"]:
                cv2.drawMarker(bgr, piv, white, cv2.MARKER_TILTED_CROSS, 14, 2, cv2.LINE_AA)
            txt = f"theta {rec['theta']:+.2f} deg"
            if rec.get("speed") is not None:
                txt += f"   v {rec['speed']:.2f} m/s"
            color = white
        else:
            txt, color = f"Markers not found ({rec['blobs']} candidate(s))", red
        state = ("LOCKED" if rec.get("locked") else "ACQUIRING") + \
            (f" - {rec['state']}" if rec.get("state") and rec.get("state") != "tracking" else "") + \
            ("" if rec.get("top_seen", True) or not rec["ok"] else "  top: anchored") + \
            (f"  conf {rec['conf']:.2f}" if rec.get("conf") is not None else "")
        y = 10
        for line, col, sc in ((txt, color, 0.8), (state, (200, 200, 200), 0.55)):
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, sc, 2 if sc > 0.6 else 1)
            cv2.rectangle(bgr, (10, y), (24 + tw, y + 16 + th), (0, 0, 0), -1)
            cv2.putText(bgr, line, (17, y + 8 + th), cv2.FONT_HERSHEY_SIMPLEX, sc, col, 2 if sc > 0.6 else 1, cv2.LINE_AA)
            y += 20 + th

    # -- CSV logging
    LOG_COLS = ["iso_time", "t_unix", "detected", "top_x", "top_y", "bot_x", "bot_y",
                "theta_deg", "theta_mean_deg", "theta_std_deg", "speed_mean_ms", "ref_speed_ms", "note"]

    def start_log(self, name, ref_speed):
        self.stop_log()
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", name or "run").strip("_") or "run"
        path = LOG_DIR / f"{safe}_{datetime.now():%Y%m%d_%H%M%S}.csv"
        with self.lock:
            self.log_file = open(path, "w", newline="")
            self.log_writer = csv.writer(self.log_file)
            self.log_writer.writerow(self.LOG_COLS)
            self.log_info = {"file": path.name, "rows": 0, "started": time.time(),
                             "ref_speed": ref_speed, "note": ""}
        return self.log_info

    def _log_row(self, r):
        li = self.log_info
        f = lambda v, n=4: "" if v is None else round(v, n)
        self.log_writer.writerow([
            datetime.fromtimestamp(r["t"]).isoformat(timespec="milliseconds"), f"{r['t']:.4f}", int(r["ok"]),
            *(r.get("top") or ["", ""]), *(r.get("bot") or ["", ""]),
            f(r.get("theta")), f(r.get("mean")), f(r.get("std")), f(r.get("speed")),
            "" if li["ref_speed"] is None else li["ref_speed"], li["note"]])
        li["rows"] += 1
        li["note"] = ""  # a note is written on one row only

    def stop_log(self):
        with self.lock:
            if self.log_file:
                self.log_file.close()
            info, self.log_file, self.log_writer, self.log_info = self.log_info, None, None, None
        return info


# --------------------------------------------------------------------------- camera

class StreamingOutput(io.BufferedIOBase):
    def __init__(self):
        self.frame = None
        self.frame_id = 0
        self.cond = threading.Condition()
        self.times = deque(maxlen=60)

    def write(self, buf):
        with self.cond:
            self.frame = bytes(buf)
            self.frame_id += 1
            self.times.append(time.monotonic())
            self.cond.notify_all()
        return len(buf)

    def fps(self):
        t = list(self.times)
        if len(t) < 2 or time.monotonic() - t[-1] > 2:
            return 0.0
        return (len(t) - 1) / (t[-1] - t[0])


SLIDERS = {
    "Brightness": (-1.0, 1.0, 0.0, 0.05),
    "Contrast": (0.0, 4.0, 1.0, 0.05),
    "Saturation": (0.0, 4.0, 1.0, 0.05),
    "Sharpness": (0.0, 8.0, 1.0, 0.1),
    "ExposureValue": (-4.0, 4.0, 0.0, 0.1),
}
AWB_MODES = {m: getattr(lc.AwbModeEnum, m) for m in
             ("Auto", "Incandescent", "Tungsten", "Fluorescent", "Indoor", "Daylight", "Cloudy")}


class Camera:
    def __init__(self, size, fps, quality, hflip, vflip, sensor=None, bit_depth=8):
        self.picam2 = Picamera2()
        self.model = self.picam2.camera_properties.get("Model", "unknown")
        self.sensor_res = self.picam2.camera_properties.get("PixelArraySize")
        cfg_ = self.picam2.create_video_configuration(
            main={"size": size, "format": "RGB888"},   # BGR byte order -> OpenCV-native
            controls={"FrameRate": fps},
            # 8-bit raw: the 12-bit 2028x1080 mode tops out at 62.8 fps, the 8-bit one at 92 fps
            sensor={"output_size": sensor, "bit_depth": bit_depth} if sensor else {},
            transform=Transform(hflip=hflip, vflip=vflip),
            buffer_count=10,                            # slack so processing jitter does not drop frames
        )
        self.picam2.configure(cfg_)
        self.size = self.picam2.camera_configuration()["main"]["size"]
        self.output = StreamingOutput()
        self.started = time.time()
        self.settings = {k: v[2] for k, v in SLIDERS.items()}
        self.settings["AwbMode"] = "Auto"
        self.metadata, self.focus = {}, 0.0
        self.proc_ms = deque(maxlen=60)
        self.lock = threading.Lock()
        self.raw_lock, self.raw_frame, self.n_frames = threading.Lock(), None, 0
        self.stale_skipped = 0
        self.ages = deque(maxlen=200)               # capture -> callback latency (s)
        self.picam2.pre_callback = self._on_frame
        # The browser view is JPEG-encoded on its own thread at VIEW_FPS only: encoding all ~90
        # frames/s would steal the CPU the tracker needs (picamera2's encoder can't skip frames).
        self.quality, self.view_period, self.last_view = quality, 1.0 / self.VIEW_FPS, 0.0
        self.cap_times = deque(maxlen=180)
        self._view_frame, self._view_evt = None, threading.Event()
        threading.Thread(target=self._encode_loop, daemon=True, name="mjpeg").start()
        self.picam2.start()
        threading.Thread(target=self._monitor, daemon=True).start()

    VIEW_FPS = 20

    def _encode_loop(self):
        while True:
            self._view_evt.wait()
            self._view_evt.clear()
            frame, self._view_frame = self._view_frame, None
            if frame is None:
                continue
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if ok:
                self.output.write(jpg.tobytes())

    def capture_fps(self):
        t = list(self.cap_times)
        if len(t) < 2 or time.monotonic() - t[-1] > 2:
            return 0.0
        return (len(t) - 1) / (t[-1] - t[0])

    def _on_frame(self, request):
        t0 = time.perf_counter()
        try:
            # time the frame was captured (sensor clock is CLOCK_MONOTONIC), not when we got to it
            md = request.get_metadata()
            ts = md.get("SensorTimestamp")
            now = time.monotonic()
            t_cap = ts / 1e9 if ts and abs(ts / 1e9 - now) < 1.0 else now
            self.ages.append(now - t_cap)
            if now - t_cap > 0.10:                   # real backlog only: drop stale frames to catch up
                self.stale_skipped += 1
                return
            with MappedArray(request, "main") as m:
                self.n_frames += 1
                if self.n_frames % 15 == 0:          # un-annotated copy for colour learning
                    with self.raw_lock:
                        self.raw_frame = m.array.copy()
                if self.n_frames % 15 == 0:          # metadata + focus score: full-res patch on the top marker
                    h, w = m.array.shape[:2]
                    fx, fy = (tracker.latest.get("top") or (w / 2, h / 2))
                    x0, y0 = int(min(max(0, fx - 160), w - 320)), int(min(max(0, fy - 120), h - 240))
                    c = cv2.cvtColor(m.array[y0:y0 + 240, x0:x0 + 320], cv2.COLOR_BGR2GRAY)
                    with self.lock:
                        self.metadata, self.focus = md, float(cv2.Laplacian(c, cv2.CV_64F).var())
                rec, mask = tracker.process(m.array, t_cap)
                if recorder is not None:              # clean frame (before the overlay is drawn)
                    recorder.submit(m.array, t_cap, rec)
                self.cap_times.append(now)
                if now - self.last_view >= self.view_period:   # hand a frame to the view encoder
                    self.last_view = now
                    tracker.draw(m.array, rec, mask)
                    self._view_frame = m.array.copy()
                    self._view_evt.set()
        except Exception as e:
            print("tracking error:", e)
        self.proc_ms.append((time.perf_counter() - t0) * 1000)

    def _monitor(self):
        """Marker exposure assist ~2x/s. (Metadata and focus are taken in _on_frame: calling
        capture_request() here stalled the pipeline and cost ~20 fps.)"""
        lost_since, search_i = None, 0
        while True:
            try:
                lost_since, search_i = self._exposure_assist(lost_since, search_i)
            except Exception as e:
                print("exposure assist error:", e)
            time.sleep(0.5)

    EV_RANGE = (-2.0, 3.0)

    def _exposure_assist(self, last_step, _unused):
        """Gently keep the markers from clipping or going dark, only while they are tracked.
        Never searches: when the markers are lost the exposure is held, because changing it
        changes the marker colours and makes re-acquisition harder (a feedback loop).
        Steps of 0.1 EV at most every 2 s, only outside a wide band [100, 248], within ±1 EV."""
        if not cfg["auto_exposure"]:
            return None, 0
        rec, info = tracker.latest, tracker.info
        now = time.time()
        if not rec.get("ok") or (last_step and now - last_step < 2.0):
            return last_step, 0
        peaks = [p for p in (info.get("peak") or []) if p is not None]
        if not peaks:
            return last_step, 0
        ev, pk = self.settings["ExposureValue"], max(peaks)
        if pk > 248:
            ev -= 0.1
        elif pk < 100:
            ev += 0.1
        ev = max(self.EV_RANGE[0], min(self.EV_RANGE[1], round(ev, 2)))
        if ev != self.settings["ExposureValue"]:
            self.set_controls({"ExposureValue": ev})
            return now, 0
        return last_step, 0

    def set_controls(self, data):
        ctrls = {}
        for k, v in data.items():
            if k in SLIDERS:
                lo, hi, _, _ = SLIDERS[k]
                ctrls[k] = self.settings[k] = max(lo, min(hi, float(v)))
            elif k == "AwbMode" and v in AWB_MODES:
                ctrls["AwbMode"], self.settings[k] = AWB_MODES[v], v
        if ctrls:
            self.picam2.set_controls(ctrls)
        return self.settings

    def status(self):
        with self.lock:
            md, focus = dict(self.metadata), self.focus
        return {
            "camera": {
                "model": self.model,
                "sensor": list(self.sensor_res) if self.sensor_res else None,
                "stream": list(self.size),
                "fps": round(self.capture_fps(), 1),          # frames tracked per second
                "view_fps": round(self.output.fps(), 1),      # browser stream
                "stale_skipped": self.stale_skipped,
                "latency_ms": round(float(np.median(self.ages)) * 1000, 1) if self.ages else None,
                "frames": self.output.frame_id,
                "frame_kb": round(len(self.output.frame or b"") / 1024, 1),
                "uptime_s": int(time.time() - self.started),
                "clients": clients["n"],
                "proc_ms": round(float(np.mean(self.proc_ms)), 1) if self.proc_ms else None,
            },
            "exposure": {
                "exposure_us": md.get("ExposureTime"),
                "frame_us": md.get("FrameDuration"),
                "analogue_gain": round(md.get("AnalogueGain", 0), 2),
                "lux": round(md.get("Lux", 0), 1),
                "colour_temp_k": md.get("ColourTemperature"),
            },
            "focus": round(focus, 1),
            "auto_exposure": cfg["auto_exposure"],
            "system": system_stats(),
            "settings": self.settings,
            "serial": streamer.status() if streamer else None,
            "recording": recorder.status() if recorder else None,
        }


def system_stats():
    def read(p):
        try:
            return Path(p).read_text().strip()
        except OSError:
            return None
    temp = read("/sys/class/thermal/thermal_zone0/temp")
    mem = {}
    for line in (read("/proc/meminfo") or "").splitlines():
        k, v = line.split(":", 1)
        mem[k] = int(v.split()[0])
    total, avail = mem.get("MemTotal", 0), mem.get("MemAvailable", 0)
    return {
        "cpu_temp_c": round(int(temp) / 1000, 1) if temp else None,
        "load": [round(x, 2) for x in os.getloadavg()],
        "mem_used_pct": round(100 * (total - avail) / total, 1) if total else None,
    }


# --------------------------------------------------------------------------- web

app = Flask(__name__)
cfg = Config()
tracker = Tracker()
cam: Camera = None
streamer: SpeedStreamer = None
recorder: Recorder = None
clients = {"n": 0}
clients_lock = threading.Lock()


def public_cfg():
    return {k: v for k, v in cfg.data.items()}


@app.route("/")
def index():
    return render_template("index.html", sliders=SLIDERS, awb_modes=list(AWB_MODES))


@app.route("/stream.mjpg")
def stream():
    def gen():
        with clients_lock:
            clients["n"] += 1
        try:
            last = -1
            while True:
                with cam.output.cond:
                    cam.output.cond.wait_for(lambda: cam.output.frame_id != last, timeout=5)
                    frame, last = cam.output.frame, cam.output.frame_id
                if frame is None:
                    continue
                yield (b"--FRAME\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n")
        finally:
            with clients_lock:
                clients["n"] -= 1
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=FRAME",
                    headers={"Cache-Control": "no-cache, private", "Pragma": "no-cache"})


def _clean(rec):
    out = {}
    for k, v in rec.items():
        if isinstance(v, float):
            out[k] = None if math.isnan(v) else round(v, 4)
        else:
            out[k] = v
    return out


@app.route("/api/events")
def events():
    """Server-sent events: tracking state at 10 Hz."""
    def gen():
        while True:
            with tracker.lock:
                rec = dict(tracker.latest)
                log = dict(tracker.log_info) if tracker.log_info else None
            rec = _clean(rec)
            rec["log"] = log
            yield f"data: {json.dumps(rec)}\n\n"
            time.sleep(0.1)
    return Response(gen(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.route("/api/status")
def api_status():
    return jsonify(cam.status())


@app.route("/api/config", methods=["GET", "POST"])
def api_config():
    if request.method == "POST":
        d = request.get_json(force=True) or {}
        ch = {}
        if "sensitivity" in d:
            ch["sensitivity"] = max(1.0, min(6.0, float(d["sensitivity"])))
        if "max_swing_deg" in d:
            ch["max_swing_deg"] = max(10.0, min(89.0, float(d["max_swing_deg"])))
        if d.get("view") in ("normal", "mask", "detector"):
            ch["view"] = d["view"]
        for k in ("normalize", "adapt", "auto_exposure"):
            if k in d:
                ch[k] = bool(d[k])
        if "min_area" in d:
            ch["min_area"] = max(1, int(d["min_area"]))
        if "deadband_deg" in d:
            ch["deadband_deg"] = max(0.0, min(5.0, float(d["deadband_deg"])))
        if "window_s" in d:
            ch["window_s"] = max(0.1, min(60.0, float(d["window_s"])))
        if d.get("model") in ("sqrt", "power", "interp", "physics", "gt_fit"):
            ch["model"] = d["model"]
        if "physics" in d:
            p = dict(cfg["physics"])
            for k in ("mass_kg", "area_m2", "cd", "rho"):
                if k in d["physics"]:
                    v = d["physics"][k]
                    p[k] = float(v) if v not in (None, "") else None
            ch["physics"] = p
        if "overlay" in d:
            ch["overlay"] = bool(d["overlay"])
        cfg.update(ch)
    return config_response()


def detector_public():
    det = tracker.det
    return {"model": det.model(), "default_model": DEFAULT_MODEL, "swatch": det.model_rgb(),
            "anchor": det.anchor_public(), "info": tracker.info}


def config_response():
    return jsonify(config=public_cfg(), fit=fit_public(cfg.fit), detector=detector_public())


@app.route("/api/zero", methods=["POST"])
def api_zero():
    rec = tracker.latest
    if rec.get("raw_mean") is None:
        return jsonify(error="Markers not detected - cannot zero"), 409
    det = tracker.det
    top = det.anchor["top"] if det.anchor else rec["top"]
    top_area = det.anchor["top_area"] if det.anchor else rec["areas"][0]
    piv = tracker.pivot(top)
    anchor = {"top": list(top), "top_area": top_area, "bot_area": rec["areas"][1],
              "arm": math.dist(piv, rec["bot"]), "rest_deg": rec["raw_mean"]}
    det.set_anchor(anchor)
    cfg.update({"zero_deg": rec["raw_mean"], "anchor": det.anchor_public(), "color_model": det.model()})
    return jsonify(zero_deg=cfg["zero_deg"], anchor=cfg["anchor"])


def auto_teach(n_frames=4):
    """No-click colour teaching: autoteach.find_markers on a few frames (they must agree), then learn
    the colour at both markers exactly as two clicks would, and re-acquire the rig from scratch."""
    det, hits, frame = tracker.det, [], None
    for i in range(n_frames):
        if i:
            time.sleep(0.27)                      # raw_frame refreshes every 15 frames
        with cam.raw_lock:
            frame = None if cam.raw_frame is None else cam.raw_frame.copy()
        if frame is None:
            return {"ok": False, "error": "No camera frame yet"}
        r = autoteach.find_markers(frame, cfg["rig_profile"])
        if r and r[2] < 0.8:
            hits.append((r[0], r[1], frame))
    if len(hits) < max(2, n_frames - 1):
        return {"ok": False, "error": f"Markers not found reliably ({len(hits)}/{n_frames} frames) - is the pendulum "
                                      "hanging still and fully in view? Otherwise use Teach colour and click them"}
    tops, bots = np.array([h[0] for h in hits]), np.array([h[1] for h in hits])
    mt, mb = np.median(tops, 0), np.median(bots, 0)
    if np.max(np.hypot(*(tops - mt).T)) > 25 or np.max(np.hypot(*(bots - mb).T)) > 25:
        return {"ok": False, "error": "Marker search was inconsistent between frames - hold the pendulum still and retry"}
    frame = hits[-1][2]
    p1, p2 = det.learn_at(frame, *mt), det.learn_at(frame, *mb)
    if p1 is None or p2 is None:
        return {"ok": False, "error": "Found the markers but could not sample their colour - use Teach colour"}
    px = (np.concatenate([p1[0], p2[0]]), np.concatenate([p1[1], p2[1]]))
    tracker.learn_px = px
    det.fit_samples(*px)
    det.clear_anchor()                            # fresh mount: forget the old geometry and view
    tracker.clear_window()
    tracker.view.reset_sums()
    cfg.update({"color_model": det.model(), "anchor": None, "rig_profile": None})
    return {"ok": True, "top": mt.tolist(), "bot": mb.tolist()}


@app.route("/api/detector", methods=["POST"])
def api_detector():
    d = request.get_json(force=True) or {}
    det, act = tracker.det, d.get("action")
    if act == "learn":                       # click on a marker to teach its colour
        with cam.raw_lock:
            frame = None if cam.raw_frame is None else cam.raw_frame.copy()
        if frame is None:
            return jsonify(error="No frame yet"), 503
        px = det.learn_at(frame, float(d["x"]), float(d["y"]))
        if px is None:
            return jsonify(error="That spot isn't a coloured region - click the middle of a marker"), 409
        prev = getattr(tracker, "learn_px", None)
        if prev is not None and d.get("add"):  # pool samples from several clicks (both markers)
            px = (np.concatenate([prev[0], px[0]]), np.concatenate([prev[1], px[1]]))
        tracker.learn_px = px
        det.fit_samples(*px)
        cfg.update({"color_model": det.model()})
    elif act == "reset_model":
        det.reset_model()
        tracker.learn_px = None
        cfg.update({"color_model": None})
    elif act == "autoteach":                 # find both markers by the rig's shape, teach their colour
        res = auto_teach()
        if not res["ok"]:
            return jsonify(error=res["error"]), 409
    elif act == "reacquire":                 # camera / rig moved: forget the locked geometry
        det.clear_anchor()
        tracker.clear_window()
        tracker.view.reset_sums()            # camera may have moved: re-learn its view (keeps the last k meanwhile)
        cfg.update({"anchor": None, "rig_profile": None})
    else:
        return jsonify(error="bad action"), 400
    return config_response()


@app.route("/api/pivot", methods=["POST"])
def api_pivot():
    d = request.get_json(force=True) or {}
    if d.get("reset"):
        cfg.update({"pivot_offset": None})
    else:
        rec = tracker.latest
        if not rec.get("ok"):
            return jsonify(error="Markers not detected - cannot set pivot"), 409
        cfg.update({"pivot_offset": [float(d["x"]) - rec["top"][0], float(d["y"]) - rec["top"][1]]})
    tracker.clear_window()
    tracker.det.clear_anchor()          # arm length is measured from the pivot -> re-lock
    cfg.update({"anchor": None})
    return jsonify(pivot_offset=cfg["pivot_offset"],
                   note="Pivot changed: re-zero at no wind for an accurate angle.")


@app.route("/api/calib", methods=["POST", "DELETE"])
def api_calib():
    pts = list(cfg["calib"])
    if request.method == "DELETE":
        i = request.args.get("i")
        pts = [] if i is None else [p for j, p in enumerate(pts) if j != int(i)]
    else:
        d = request.get_json(force=True) or {}
        speed = float(d["speed"])
        if "deg" in d and d["deg"] not in (None, ""):   # manual entry
            pt = {"deg": float(d["deg"]), "speed": speed, "std": None, "n": None}
        else:                                            # capture current windowed mean
            rec = tracker.latest
            if rec.get("mean") is None:
                return jsonify(error="Markers not detected - cannot capture"), 409
            pt = {"deg": round(rec["mean"], 4), "speed": speed, "std": round(rec["std"], 4), "n": rec["n"]}
        pt["t"] = datetime.now().isoformat(timespec="seconds")
        pts.append(pt)
    cfg.update({"calib": pts})
    return config_response()


@app.route("/api/log", methods=["POST"])
def api_log():
    d = request.get_json(force=True) or {}
    act = d.get("action")
    ref = d.get("ref_speed")
    ref = float(ref) if ref not in (None, "") else None
    if act == "start":
        return jsonify(log=tracker.start_log(d.get("name"), ref))
    if act == "stop":
        return jsonify(log=tracker.stop_log())
    if act == "update" and tracker.log_info:
        with tracker.lock:
            tracker.log_info["ref_speed"] = ref
            if d.get("note"):
                tracker.log_info["note"] = str(d["note"])[:200]
        return jsonify(log=tracker.log_info)
    return jsonify(error="bad action"), 400


@app.route("/api/logs")
def api_logs():
    files = sorted(LOG_DIR.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    return jsonify([{"name": p.name, "kb": round(p.stat().st_size / 1024, 1),
                     "mtime": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds")}
                    for p in files[:50]])


@app.route("/logs/<name>")
def get_log(name):
    p = LOG_DIR / name
    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.csv", name) or not p.is_file():
        abort(404)
    return send_file(p, as_attachment=True, download_name=name)


@app.route("/api/record", methods=["GET", "POST"])
def api_record():
    """Video recording: POST {"action": "start", "name": "..."} or {"action": "stop"}."""
    if request.method == "POST":
        d = request.get_json(force=True) or {}
        if d.get("action") == "start":
            st = recorder.start(d.get("name"))
            if not st["active"]:
                return jsonify(error=st["reason"] or "could not start", recording=st), 409
        elif d.get("action") == "stop":
            recorder.stop()
        else:
            return jsonify(error="bad action"), 400
    return jsonify(recording=recorder.status())


@app.route("/api/controls", methods=["POST"])
def api_controls():
    d = request.get_json(force=True) or {}
    out = cam.set_controls(d)
    if "ExposureValue" in d:                       # a user-set exposure is kept across restarts
        cfg.update({"exposure_ev": out["ExposureValue"]})
    return jsonify(out)


@app.route("/snapshot")
def snapshot():
    frame = cam.output.frame
    if frame is None:
        return "No frame yet", 503
    name = datetime.now().strftime("snap_%Y%m%d_%H%M%S.jpg")
    (SNAP_DIR / name).write_bytes(frame)
    return send_file(io.BytesIO(frame), mimetype="image/jpeg", as_attachment=True, download_name=name)


# Uncalibrated fallback: drag balance tan(theta) = 0.5 rho Cd A v^2 / (m g) with rough placeholder
# values (overridden by any mass / area / Cd entered in the dashboard's physics fields).
ESTIMATE = {"mass_kg": 0.010, "area_m2": 0.001, "cd": 1.2, "rho": 1.225}
ESTIMATE_REL_UNC = 0.5          # +-50 %: the placeholder parameters are guesses


def speed_function():
    """(f(theta_deg) -> m/s, is_estimate). Uses the configured model if it is usable (calibrated),
    otherwise the placeholder drag-balance estimate, so speeds are always available."""
    fit = cfg.fit
    if fit["f"]:
        return fit["f"], False
    p = {k: (cfg["physics"].get(k) or v) for k, v in ESTIMATE.items()}
    k = math.sqrt(2 * p["mass_kg"] * G / (p["rho"] * p["cd"] * p["area_m2"]))
    return (lambda d, k=k: k * _s(d)), True


def _stream_speed(theta):
    """Speed (m/s) for a zeroed angle, with the dashboard's model (or the estimate) and deadband."""
    f, _ = speed_function()
    return 0.0 if abs(theta) < cfg["deadband_deg"] else max(0.0, f(theta))


def _model_unc(v):
    """Model part of the streamed uncertainty (m/s): calibration RMS residual, or +-50 % if estimated."""
    _, est = speed_function()
    return ESTIMATE_REL_UNC * abs(v) if est else cfg.fit.get("rms", 0.0)


def main():
    global cam, streamer, recorder
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0", help="bind address (0.0.0.0 = whole LAN)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--size", default="1352x1014", help="processing/stream resolution WxH")
    ap.add_argument("--sensor", default="2028x1520",
                    help="sensor mode WxH (2028x1080 ~92 fps cropped, 2028x1520 ~66 fps full view; 'auto' = let libcamera pick)")
    ap.add_argument("--bit-depth", type=int, default=8, choices=(8, 10, 12),
                    help="sensor raw bit depth (8 = fastest: 2028x1080 up to 92 fps)")
    ap.add_argument("--fps", type=float, default=60,
                    help="capture rate: keep it below what tracking sustains (~80) so frames don't queue up and add latency")
    ap.add_argument("--serial", default="/dev/ttyAMA0", help="serial port for the speed stream ('none' to disable)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--rate", type=float, default=200, help="speed stream rate (Hz)")
    ap.add_argument("--stream-log", default=str(LOG_DIR / "stream"),
                    help="folder for the per-reading CSV log of the serial stream (UK time); 'none' to disable")
    ap.add_argument("--stream-log-days", type=float, default=7, help="delete stream logs older than this")
    ap.add_argument("--record", action="store_true",
                    help="start video recording at launch (~13 GB/hour at 60 fps; stops itself below 3 GB free)")
    ap.add_argument("--record-name", default="run", help="name added to the recording folder (with --record)")
    ap.add_argument("--record-quality", type=int, default=85, help="JPEG quality of recorded frames")
    ap.add_argument("--record-segment", type=float, default=300, help="seconds per recorded part file")
    ap.add_argument("--quality", type=int, default=80, help="JPEG quality 1-100")
    ap.add_argument("--hflip", action="store_true", help="mirror image horizontally")
    ap.add_argument("--vflip", action="store_true", help="flip image vertically")
    a = ap.parse_args()
    import signal
    import sys
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))   # windtunnel / systemctl stop: shut down cleanly
    if os.environ.get("SAMPLE_S"):                 # debug: where does each thread spend its time?
        from windsensor import sampler
        sampler.start(float(os.environ["SAMPLE_S"]))
    w, h = map(int, a.size.lower().split("x"))
    sensor = None if a.sensor == "auto" else tuple(map(int, a.sensor.lower().split("x")))
    if a.serial.lower() != "none":
        streamer = SpeedStreamer(a.serial, a.baud, a.rate, speed_fn=_stream_speed,
                                 cal_rms_fn=_model_unc,
                                 window_fn=lambda: cfg["window_s"], zero_fn=lambda: cfg["zero_deg"],
                                 log_dir=None if a.stream_log.lower() == "none" else a.stream_log,
                                 log_days=a.stream_log_days).start()
    recorder = Recorder(BASE / "recordings", quality=a.record_quality, segment_s=a.record_segment)
    cam = Camera((w, h), a.fps, a.quality, a.hflip, a.vflip, sensor, a.bit_depth)
    if cfg["exposure_ev"]:
        cam.set_controls({"ExposureValue": cfg["exposure_ev"]})
    if a.record:
        st = recorder.start(a.record_name)
        print(f"Recording video -> {BASE / 'recordings' / st['session']}" if st["active"]
              else f"Video recording NOT started: {st['reason']}", flush=True)
    print(f"Streaming {cam.model} at {cam.size[0]}x{cam.size[1]} -> http://{a.host}:{a.port}/")
    try:
        app.run(host=a.host, port=a.port, threaded=True, use_reloader=False)
    finally:
        tracker.stop_log()
        if recorder:
            recorder.close()
        if streamer:
            streamer.stop()
        cam.picam2.stop()


if __name__ == "__main__":
    main()
