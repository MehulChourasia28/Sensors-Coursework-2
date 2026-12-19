"""Robust two-marker detector for the wind-tunnel pendulum.

Pipeline (per frame, at half resolution for speed):
  1. Normalise  - per-channel auto-levels (percentile stretch, smoothed over time).
                  Removes the white veil/haze of a glass panel and its colour tint,
                  and compensates exposure / white-balance drift.
  2. Colour     - convert to CIELAB and score each pixel against a marker colour model
                  in polar (a*, b*) form: hue angle (Gaussian) + chroma (one-sided, so
                  haze-greyed markers still pass but grey/white things don't).
                  Lightness is ignored; pixels with a clipped raw channel are excluded
                  because their hue is unreliable.
  3. Blobs      - threshold, morphological clean-up, connected components.
                  If nothing usable passes, the threshold is relaxed step by step.
  4. Geometry   - ACQUIRE: pick the best (top, bottom) pair: bottom below top, within
                  the swing range, similar colour, good blob quality.
                  LOCKED: once the rig is known (auto after a stable second, or when
                  zeroing), the fixed top marker becomes a smoothed anchor and the bottom
                  marker is only searched at the known arm length from the pivot.
                  Glare/reflections hiding the top marker then don't matter, and
                  orange-ish background objects are rejected.
  5. Refine     - bottom (and top) centroids recomputed at full resolution (sub-pixel).
  6. Adapt      - on confident detections the colour model drifts towards the pixels
                  actually seen, to follow slow lighting changes.
"""
import math
import threading
import time

import cv2
import numpy as np

from windsensor.rig_tracker import ColourModel, RigTracker

DEFAULT_MODEL = {"h_mu": 50.0, "h_sd": 8.0, "c_mu": 55.0, "c_sd": 15.0}  # measured on the rig: tab ~h50, board ~h60-85
H_SD_RANGE, C_SD_RANGE = (3.0, 15.0), (5.0, 30.0)
SCALE = 4.0  # full-res px per coarse-search px (refinement is done at full res)


def _regularise(m):
    return {"h_mu": float(m["h_mu"]) % 360.0,
            "h_sd": float(np.clip(m["h_sd"], *H_SD_RANGE)),
            "c_mu": float(np.clip(m["c_mu"], 15.0, 120.0)),
            "c_sd": float(np.clip(m["c_sd"], *C_SD_RANGE))}


def _hue_stats(h_deg):
    """Circular mean and std (degrees) of hue angles."""
    r = np.radians(h_deg)
    s, c = float(np.sin(r).mean()), float(np.cos(r).mean())
    R = min(1.0, math.hypot(s, c))
    return math.degrees(math.atan2(s, c)) % 360.0, math.degrees(math.sqrt(max(0.0, -2 * math.log(max(R, 1e-9)))))


class _LazyLUT:
    """Hue/chroma maps are only needed inside blobs: look them up on demand."""
    def __init__(self, lut, idx):
        self.lut, self.idx = lut, idx

    def __getitem__(self, key):
        return self.lut[self.idx[key]]


def _hue_diff(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


class MarkerDetector:
    """params (dict, read live): sensitivity, min_area, normalize, adapt, adapt_rate,
    max_swing_deg, pivot_offset ([dx, dy] from top marker or None)."""

    def __init__(self, params, anchor=None):
        self.p = params
        self.lock = threading.Lock()
        self.levels = None
        self.lut = None
        self.frame_i = 0
        self.anchor = None       # locked rig geometry
        self.track = None        # acquisition-phase track
        self.stable = 0          # consecutive good acquisitions (for auto-lock)
        self.top_fast = None     # fast EMA of measured top (camera-moved detection)
        self.top_off_frames = 0
        self.bot_prev = None
        self.bot_vel = (0.0, 0.0)  # px/frame, for predicting the bottom marker during fast swings
        self.miss = 0
        self.last_ok_t = time.monotonic()  # for dropping a stale lock
        self.template = None
        self.top_seen_t = float("-inf")      # last time the top marker was actually seen
        self.rig = None                      # geometry-constrained tracker, active while locked
        self.want_mask = False               # the dashboard's mask view needs a colour mask
        self.set_model(params.get("color_model") or DEFAULT_MODEL)
        if anchor:
            self.set_anchor(anchor)

    # ------------------------------------------------------------------ colour model
    def set_model(self, model):
        if not model or "h_mu" not in model:
            model = DEFAULT_MODEL
        with self.lock:
            self.m = _regularise(model)
        self._lut_force = True

    def model(self):
        with self.lock:
            return {k: round(v, 2) for k, v in self.m.items()}

    def model_rgb(self):
        with self.lock:
            h, c = math.radians(self.m["h_mu"]), self.m["c_mu"]
        lab = np.uint8([[[165, int(np.clip(c * math.cos(h) + 128, 0, 255)), int(np.clip(c * math.sin(h) + 128, 0, 255))]]])
        b, g, r = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0, 0]
        return f"#{r:02x}{g:02x}{b:02x}"

    def reset_model(self):
        self.set_model(DEFAULT_MODEL)

    # ------------------------------------------------------------------ rig anchor
    def set_anchor(self, a):
        """a = {"top": [x, y], "top_area": n, "bot_area": n, "arm": L (pivot->bottom, full-res px), "rest_deg": angle}"""
        self.anchor = {"top": tuple(a["top"]), "top_area": float(a["top_area"]), "arm": float(a["arm"]),
                       "bot_area": float(a.get("bot_area") or 0), "rest_deg": float(a.get("rest_deg", 0.0))}
        self.top_fast, self.top_off_frames = self.anchor["top"], 0
        if self.rig is not None:           # re-zero: keep the learned rig, just update its rest angle
            self.rig.rest_deg = self.anchor["rest_deg"]
        if self.template is None:   # remembered rig shape, used to re-acquire safely after a timeout
            self.template = {"span": self.anchor["arm"], "top_area": self.anchor["top_area"],
                             "bot_area": self.anchor["bot_area"], "top_hue": None, "bot_hue": None}

    def clear_anchor(self, keep_template=False):
        """keep_template=True (automatic timeout): re-acquire only a pair shaped like the known rig.
        False (user pressed re-acquire / changed the pivot): forget the rig completely."""
        self.anchor, self.track, self.stable, self.bot_prev = None, None, 0, None
        self.bot_vel = (0.0, 0.0)
        self.rig = None
        if not keep_template:
            self.template = None

    def anchor_public(self):
        a = self.anchor
        if not a:
            return None
        return {"top": [round(a["top"][0], 2), round(a["top"][1], 2)], "top_area": round(a["top_area"]),
                "bot_area": round(a["bot_area"]), "arm": round(a["arm"], 2), "rest_deg": round(a["rest_deg"], 3)}

    def pivot_of(self, top):
        off = self.p.get("pivot_offset") or [0, 0]
        return top[0] + off[0], top[1] + off[1]

    # ------------------------------------------------------------------ stage 1: normalise
    def _update_levels(self, bgr_full):
        if not self.p.get("normalize", True):
            self.lut = None
            return
        if self.lut is not None and self.frame_i % 15:   # ~6x/s at 90 fps; levels are smoothed anyway
            return
        # sparse sample of the whole frame (not just the ROI), so the levels don't jump when the ROI changes
        sub = np.ascontiguousarray(bgr_full[::16, ::16]).reshape(-1, 3)
        lo = np.percentile(sub, 1.0, axis=0)
        hi = np.percentile(sub, 99.0, axis=0)
        hi = np.maximum(hi, lo + 30)           # never amplify a channel more than ~8x
        if self.levels is None:
            self.levels = (lo, hi)
        else:
            # locked: change very slowly, so a hand or glare entering the frame doesn't shift every colour
            a = 0.05 if self.rig is not None else 0.3
            self.levels = (self.levels[0] * (1 - a) + lo * a, self.levels[1] * (1 - a) + hi * a)
        lo, hi = self.levels
        x = np.arange(256, dtype=np.float32)
        self.lut = np.stack([np.clip((x - lo[c]) * 255.0 / (hi[c] - lo[c]), 0, 255) for c in range(3)], 1) \
            .astype(np.uint8).reshape(256, 1, 3)

    def normalise(self, bgr):
        return cv2.LUT(bgr, self.lut) if self.lut is not None else bgr

    # ------------------------------------------------------------------ stage 2: colour score
    def _tables(self):
        """Per-(a*, b*) lookup tables for colour distance, hue and chroma.
        8-bit Lab has only 65 536 (a*, b*) pairs, so per-pixel maths becomes a table lookup.
        Rebuilt when the colour model changes (at most every 10 frames while adapting)."""
        with self.lock:
            key = tuple(round(v, 3) for v in self.m.values())
            m = dict(self.m)
        if getattr(self, "_lut_key", None) == key:
            return
        if getattr(self, "_lut_key", None) is not None and self.frame_i - self._lut_frame < 10 \
                and getattr(self, "_lut_force", False) is False:
            return
        if not hasattr(self, "_h_lut"):
            ax = np.arange(256, dtype=np.float32) - 128.0
            A, B = np.meshgrid(ax, ax, indexing="ij")          # index = a*256 + b
            self._c_lut = np.hypot(A, B).ravel()
            self._h_lut = (np.degrees(np.arctan2(B, A)) % 360.0).astype(np.float32).ravel()
        dh = np.abs(self._h_lut - m["h_mu"])
        dh = np.minimum(dh, 360.0 - dh) / m["h_sd"]
        dc = np.maximum(m["c_mu"] - self._c_lut, 0) / m["c_sd"]
        d2 = (dh * dh + dc * dc).astype(np.float32)
        d2[self._c_lut < 8] = 1e6                                 # grey: hue meaningless
        self._d2_lut, self._lut_key, self._lut_frame, self._lut_force = d2, key, self.frame_i, False

    def distance2(self, bgr_raw):
        """Squared colour distance (in model SDs) of every pixel; also hue and chroma maps."""
        self._tables()
        L, a, b = cv2.split(cv2.cvtColor(self.normalise(bgr_raw), cv2.COLOR_BGR2LAB))
        idx = (a.astype(np.int32) << 8) | b
        d2 = self._d2_lut[idx]
        # dark pixels, and pixels blown out to white, have no usable hue. (A single clipped
        # channel is tolerated: an orange whose red channel saturates is still orange.)
        c0, c1, c2 = cv2.split(bgr_raw)
        bad = cv2.compare(L, 15, cv2.CMP_LT) | cv2.compare(cv2.min(cv2.min(c0, c1), c2), 235, cv2.CMP_GE)
        d2[bad > 0] = 1e6
        return d2, _LazyLUT(self._h_lut, idx), _LazyLUT(self._c_lut, idx)

    def mask_from(self, d2, relax=1.0):
        thr = (self.p.get("sensitivity", 3.0) * relax) ** 2
        m = (d2 < thr).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return m

    # ------------------------------------------------------------------ stage 3: blobs
    def _candidates(self, mask, d2, hmap, min_area_small, off=(0, 0), frame=None):
        """Blobs of the coarse mask. off = ROI origin in full-res px; frame = (W, H) full-res."""
        n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
        ox, oy = off
        FW, FH = frame or (mask.shape[1] * SCALE, mask.shape[0] * SCALE)
        out = []
        for i in range(1, n):
            area = int(st[i, 4])
            if area < min_area_small:
                continue
            x, y, w, h = (int(v) for v in st[i, :4])
            sel = lab[y:y + h, x:x + w] == i
            dmean = float(np.sqrt(np.minimum(d2[y:y + h, x:x + w][sel], 1e4)).mean())
            hue, _ = _hue_stats(hmap[y:y + h, x:x + w][sel])
            fill = area / float(w * h)
            fx0, fx1, fy1 = ox + x * SCALE, ox + (x + w) * SCALE, oy + (y + h) * SCALE
            edge = fx0 <= SCALE or fx1 >= FW - SCALE or fy1 >= FH - SCALE   # touching the FRAME's left/right/bottom
            q = math.sqrt(area) * (0.5 + fill) / (1.0 + dmean) ** 2 * (0.4 if edge else 1.0)
            out.append({"c": (ox + float(cen[i][0]) * SCALE, oy + float(cen[i][1]) * SCALE), "area": area * SCALE * SCALE,
                        "bbox": (x, y, w, h), "off": (ox, oy), "d": dmean, "hue": hue, "fill": fill, "q": q})
        out.sort(key=lambda c: -c["q"])
        return out[:12]

    # ------------------------------------------------------------------ stage 4a: acquisition
    def _pick_pair(self, cands):
        if len(cands) < 2:
            return None
        max_swing = math.radians(self.p.get("max_swing_deg", 60))
        acq_swing = min(max_swing, math.radians(45))      # when first locking, the pendulum is near vertical
        tr = self.track
        # a marker is a compact, clearly coloured blob: not a door, a wall or a ceiling beam
        frame_area = getattr(self, "_frame_area", 1352 * 1014)
        cands = [c for c in cands if c["area"] < 0.02 * frame_area and c["d"] < 2.6 and c["fill"] > 0.3]
        if len(cands) < 2:
            return None
        best, best_cost = None, float("inf")
        for ci in cands:
            for cj in cands:
                if ci is cj:
                    continue
                t, b = ci["c"], cj["c"]
                dx, dy = b[0] - t[0], b[1] - t[1]
                dist = math.hypot(dx, dy)
                if dy <= 0 or dist < 80 or abs(math.atan2(dx, dy)) > acq_swing:
                    continue
                if _hue_diff(ci["hue"], cj["hue"]) > 35:          # markers may differ (ball vs tape), not wildly
                    continue
                ratio = ci["area"] / cj["area"]
                if not 0.1 < ratio < 10:
                    continue
                cost = -(ci["q"] + cj["q"]) + 0.03 * _hue_diff(ci["hue"], cj["hue"])
                # gravity prior: a pendulum being acquired hangs close to vertical
                cost += 8.0 * (math.atan2(dx, dy) / acq_swing) ** 2
                cost += 0.5 * (ci["d"] + cj["d"])              # prefer strongly coloured blobs
                tp = self.template
                if tp:                                        # must look like the rig we had
                    if abs(dist - tp["span"]) / tp["span"] > 0.20:
                        continue
                    if tp["top_area"] and not 0.4 < ci["area"] / tp["top_area"] < 2.5:   # blob size is noisy:
                        continue                                                         # loose; hue does the work
                    if tp["bot_area"] and not 0.4 < cj["area"] / tp["bot_area"] < 2.5:
                        continue
                    if tp.get("top_hue") is not None and _hue_diff(ci["hue"], tp["top_hue"]) > 15:
                        continue                              # e.g. orange ball (h~58) vs beige board (h~40)
                    if tp.get("bot_hue") is not None and _hue_diff(cj["hue"], tp["bot_hue"]) > 15:
                        continue
                if tr:
                    gate = 60
                    dtop = math.dist(t, tr["top"])
                    arm_err = abs(dist - tr["arm"]) / tr["arm"]
                    if dtop > gate or arm_err > 0.15:
                        continue
                    cost += 4 * dtop / gate + 20 * arm_err
                if cost < best_cost:
                    best, best_cost = (ci, cj), cost
        return best

    # ------------------------------------------------------------------ stage 4b: locked
    def _pick_locked(self, cands):
        a = self.anchor
        top_c = None
        best = 1e9
        for c in cands:   # top: near the anchor, similar size
            dd = math.dist(c["c"], a["top"])
            ratio = c["area"] / max(a["top_area"], 1)
            if dd < 50 and 0.3 < ratio < 3 and dd < best:
                top_c, best = c, dd
        piv = self.pivot_of(a["top"])
        max_swing = self.p.get("max_swing_deg", 60)
        with self.lock:
            h_mu, h_tol = self.m["h_mu"], max(12.0, 2.0 * self.m["h_sd"])
        sens = self.p.get("sensitivity", 3.0)
        bot_c, best = None, 1e9
        for c in cands:
            if c is top_c:
                continue
            dx, dy = c["c"][0] - piv[0], c["c"][1] - piv[1]
            r = math.hypot(dx, dy)
            arm_err = abs(r - a["arm"]) / a["arm"]
            ang = math.degrees(math.atan2(dx, dy))
            if arm_err > 0.07 or abs(ang - a["rest_deg"]) > max_swing:   # rigid arm: length barely changes
                continue
            # size: allow down to 15 % (marker partly hidden by glare/reflection), not much bigger
            if a["bot_area"] and not 0.15 < c["area"] / a["bot_area"] < 3:
                continue
            if _hue_diff(c["hue"], h_mu) > h_tol:   # blob as a whole must be marker-coloured
                continue
            if c["d"] > 1.1 * sens:                 # relaxed passes may grow blobs, not admit off-colour ones
                continue
            cost = 10 * arm_err + c["d"] - 0.02 * c["q"]
            if self.bot_prev and self.miss <= 30:   # continuity: no teleporting
                # gate around a constant-velocity prediction: fast swings move ~50 px/frame,
                # but their acceleration is only a few px/frame^2
                k = 1 + self.miss
                pred = (self.bot_prev[0] + self.bot_vel[0] * k, self.bot_prev[1] + self.bot_vel[1] * k)
                jump = math.dist(c["c"], pred)
                if jump > 35 + 25 * self.miss:
                    continue
                cost += jump / 35.0
            else:                                   # no history: prefer near the rest position
                cost += 2 * abs(ang - a["rest_deg"]) / max_swing
            if cost < best:
                bot_c, best = c, cost
        return top_c, bot_c

    # ------------------------------------------------------------------ stage 5: refine
    def _refine(self, bgr_full, cand, relax):
        x, y, w, h = cand["bbox"]
        H, W = bgr_full.shape[:2]
        ox, oy = cand.get("off", (0, 0))
        x0, y0 = max(0, ox + int(x * SCALE) - 6), max(0, oy + int(y * SCALE) - 6)
        x1, y1 = min(W, ox + int((x + w) * SCALE) + 6), min(H, oy + int((y + h) * SCALE) + 6)
        roi = bgr_full[y0:y1, x0:x1]
        d2, hh, cc = self.distance2(roi)
        m = self.mask_from(d2, relax)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        fallback = (cand["c"], cand["area"], None, None)
        if n <= 1:
            return fallback
        cx, cy = cand["c"][0] - x0, cand["c"][1] - y0
        k = min(range(1, n), key=lambda i: math.dist((cx, cy), cen[i]))
        sel = lab == k
        M = cv2.moments(sel.astype(np.uint8), binaryImage=True)
        if M["m00"] == 0:
            return fallback
        peak = float(np.percentile(roi.max(axis=2)[sel], 95))   # raw brightness for exposure control
        return (x0 + M["m10"] / M["m00"], y0 + M["m01"] / M["m00"]), int(M["m00"]), (hh[sel], cc[sel]), peak

    # ------------------------------------------------------------------ region of interest
    def _roi(self, W, H):
        """Locked: only the part of the frame the pendulum can reach (pivot +- arm over the swing
        range, plus the top marker), aligned to SCALE. ~1/3 of the frame -> ~3x less work."""
        a = self.anchor
        px, py = self.pivot_of(a["top"])
        R = a["arm"] * 1.12 + 40
        sw = math.radians(min(90.0, self.p.get("max_swing_deg", 60) + abs(a["rest_deg"])))
        tx, ty = a["top"]
        tr = math.sqrt(max(a["top_area"], 1)) + 40          # top marker half-size + margin
        xa = min(px - R * math.sin(sw) - 40, tx - tr)
        xb = max(px + R * math.sin(sw) + 40, tx + tr)
        ya = min(py, ty) - tr
        yb = py + R
        q = int(SCALE)
        x0, y0 = max(0, int(xa) // q * q), max(0, int(ya) // q * q)
        x1, y1 = min(W, -(-int(xb) // q) * q), min(H, -(-int(yb) // q) * q)
        if x1 - x0 < 8 * q or y1 - y0 < 8 * q:
            return 0, 0, W, H
        return x0, y0, x1, y1

    # ------------------------------------------------------------------ main entry
    def _start_rig(self):
        """Hand a locked anchor over to the geometry-constrained tracker."""
        a = self.anchor
        px, py = self.pivot_of(a["top"])
        r = math.radians(a["rest_deg"])
        bot = (px + a["arm"] * math.sin(r), py + a["arm"] * math.cos(r))
        with self.lock:
            m = dict(self.m)
        self.rig = RigTracker(self.normalise, self.p, a["top"], bot,
                              ColourModel(m["h_mu"], m["h_sd"], m["c_mu"], m["c_sd"]))
        self.rig.rest_deg = a["rest_deg"]

    def rig_profile(self):
        """What the locked rig looks like (marker spacing, sizes, colours), for saving: after a restart,
        acquisition only accepts a pair that matches it, so background junk can't be locked onto."""
        r = self.rig
        if r is None or not r.learned or self.anchor is None:
            return None
        a = self.anchor
        return {"span": round(float(r.D), 1), "top_area": round(float(a["top_area"]), 1),
                "bot_area": round(float(a["bot_area"]), 1),
                "top_hue": round(float(r._h_ref["top_model"]), 1), "bot_hue": round(float(r._h_ref["bot_model"]), 1)}

    def set_profile(self, prof):
        if prof and prof.get("span"):
            self.template = {k: prof.get(k) for k in ("span", "top_area", "bot_area", "top_hue", "bot_hue")}

    def _small_mask(self, bgr):
        """Quarter-resolution colour mask for the dashboard's mask view (only when it is shown)."""
        H, W = bgr.shape[:2]
        small = cv2.resize(cv2.resize(bgr, (W // 2, H // 2), interpolation=cv2.INTER_LINEAR),
                           (int(W / SCALE), int(H / SCALE)), interpolation=cv2.INTER_LINEAR)
        d2, _, _ = self.distance2(small)
        return self.mask_from(d2)

    def _detect_rig(self, bgr):
        """Locked: follow the rig using its geometry (rig_tracker.py)."""
        rig = self.rig
        self._update_levels(bgr)
        pts, info = rig.track(bgr)
        info["locked"] = True
        mask = self._small_mask(bgr) if self.want_mask else None
        a = self.anchor
        if pts is None:
            self.miss += 1
            lost = rig.miss / rig.fps
            if not rig.learned:
                if lost > 2.0:                          # saved anchor doesn't match what the camera sees:
                    self.clear_anchor(keep_template=True)   # search afresh, but only for a pair shaped like the rig
                    info["auto_unlocked"] = True
            elif lost > rig.GLOBAL_AFTER_S and rig.miss % 5 == 0 and rig.reacquire(bgr):
                info["reacquired"] = True
            elif lost > rig.GIVE_UP_S:              # rig gone for good: start again from scratch
                self.clear_anchor(keep_template=True)
                info["auto_unlocked"] = True
            info["miss"] = self.miss
            return None, mask, info
        self.miss = 0
        self.last_ok_t = time.monotonic()
        (tx, ty, tarea), (bx, by, barea) = pts
        if a is None:                                      # anchor cleared from the web thread mid-frame
            return pts, mask, info
        a["top"], a["arm"] = (tx, ty), rig.D               # keep the anchor (used by Zero) current
        a["top_area"], a["bot_area"] = tarea, barea
        if info.get("top_seen"):
            self.top_seen_t = time.monotonic()
        self.bot_prev = (bx, by)
        return pts, mask, info

    def detect(self, bgr):
        """Returns (pts or None, mask_small, info).
        pts = [(x, y, area) top, (x, y, area) bottom] in full-res px."""
        self.frame_i += 1
        self._frame_area = bgr.shape[0] * bgr.shape[1]
        if self.anchor is not None and self.p.get("use_rig", True):
            if self.rig is None:
                self._start_rig()
            return self._detect_rig(bgr)
        H, W = bgr.shape[:2]
        locked = self.anchor is not None
        x0, y0, x1, y1 = self._roi(W, H) if locked and self.miss <= 10 else (0, 0, W, H)
        sub = bgr[y0:y1, x0:x1]
        sw, sh = (x1 - x0), (y1 - y0)
        # two exact 2x2 averages == a 4x4 box filter (same as INTER_AREA), but ~2x faster
        half = cv2.resize(sub, (sw // 2, sh // 2), interpolation=cv2.INTER_LINEAR)
        small = cv2.resize(half, (int(sw / SCALE), int(sh / SCALE)), interpolation=cv2.INTER_LINEAR)
        self._update_levels(bgr)
        d2, hmap, _ = self.distance2(small)
        min_area_small = max(4, self.p.get("min_area", 150) / (SCALE * SCALE))

        top_c = bot_c = None
        mask, cands, used = None, [], 1.0
        for relax in (1.0, 1.35, 1.8):            # progressive relaxation
            mask = self.mask_from(d2, relax)
            cands = self._candidates(mask, d2, hmap, min_area_small, (x0, y0), (W, H))
            if locked:
                top_c, bot_c = self._pick_locked(cands)
                ok = bot_c is not None
            else:
                pair = self._pick_pair(cands)
                ok = pair is not None
                if ok:
                    top_c, bot_c = pair
            if ok:
                used = relax
                break
        info = {"candidates": len(cands), "relax": used, "locked": locked, "top_seen": top_c is not None,
                "roi": [x0, y0, x1, y1]}
        if (x0, y0, x1, y1) != (0, 0, W, H):         # mask for the view: paste the ROI into a frame-sized one
            full = np.zeros((int(H / SCALE), int(W / SCALE)), np.uint8)
            mx, my = int(x0 / SCALE), int(y0 / SCALE)
            full[my:my + mask.shape[0], mx:mx + mask.shape[1]] = mask[:full.shape[0] - my, :full.shape[1] - mx]
            mask = full

        # A reading needs the top marker seen recently: glare may hide it briefly, but a lone
        # "bottom" next to a stale anchor (rig removed / moved) is usually background junk.
        now_t = time.monotonic()
        if top_c is not None and bot_c is not None:
            self.top_seen_t = now_t
        elif locked and bot_c is not None and now_t - self.top_seen_t > 1.0:
            bot_c = None
        if bot_c is None:
            self.miss += 1
            if self.track and self.miss > 15:
                self.track = None
            self.stable = 0
            info["miss"] = self.miss
            # rig gone for a while (removed / moved): forget the old geometry and acquire afresh,
            # otherwise a rig put back slightly elsewhere would never be found again
            if locked and time.monotonic() - self.last_ok_t > self.p.get("reacquire_s", 3.0):
                self.clear_anchor(keep_template=True)
                self.miss = 0
                info["auto_unlocked"] = True
            return None, mask, info
        self.last_ok_t = time.monotonic()
        prev_miss, self.miss = self.miss, 0

        bpos, barea, bpx, bpeak = self._refine(bgr, bot_c, used)
        tpos = tarea = tpx = tpeak = None
        if top_c is not None:
            tpos, tarea, tpx, tpeak = self._refine(bgr, top_c, used)

        if locked:
            a = self.anchor
            if tpos is not None:
                # small consistent offsets -> follow slowly; a persistent large offset -> camera moved
                self.top_fast = tuple(0.8 * o + 0.2 * n for o, n in zip(self.top_fast, tpos))
                dev = math.dist(tpos, a["top"])
                ratio = tarea / max(a["top_area"], 1)
                if dev < 4 and 0.75 < ratio < 1.33:
                    a["top"] = tuple(0.97 * o + 0.03 * n for o, n in zip(a["top"], tpos))
                    a["top_area"] = 0.97 * a["top_area"] + 0.03 * tarea
                if math.dist(self.top_fast, a["top"]) > 4 and 0.75 < ratio < 1.33:
                    self.top_off_frames += 1
                    if self.top_off_frames > 60:     # 2 s consistently elsewhere -> re-anchor
                        a["top"], self.top_off_frames = self.top_fast, 0
                        info["reanchored"] = True
                else:
                    self.top_off_frames = 0
            if a["bot_area"] and 0.7 < barea / a["bot_area"] < 1.4:
                a["bot_area"] = 0.98 * a["bot_area"] + 0.02 * barea
            top_out = (a["top"][0], a["top"][1], a["top_area"])
            tp = self.template
            if tp is not None:                  # keep the remembered rig shape current
                tp["span"] = 0.99 * tp["span"] + 0.01 * math.dist(a["top"], bpos)
                tp["top_area"], tp["bot_area"] = a["top_area"], a["bot_area"] or tp["bot_area"]
                for key, c in (("top_hue", top_c), ("bot_hue", bot_c)):   # each marker's own colour
                    if c is not None and used == 1.0:
                        if tp.get(key) is None:
                            tp[key] = c["hue"]
                        else:
                            dh = ((c["hue"] - tp[key] + 180) % 360) - 180
                            tp[key] = (tp[key] + 0.02 * dh) % 360
        else:
            top_out = (tpos[0], tpos[1], tarea)
            arm = math.dist(tpos, bpos)
            if self.track is None:
                self.track = {"top": tpos, "arm": arm}
            else:
                self.track["top"] = tuple(0.9 * o + 0.1 * n for o, n in zip(self.track["top"], tpos))
                self.track["arm"] = 0.95 * self.track["arm"] + 0.05 * arm
            # auto-lock the rig after ~1 s of consistent detections
            self.stable = self.stable + 1 if used == 1.0 else 0
            if self.stable >= 30:
                piv = self.pivot_of(tpos)
                self.set_anchor({"top": self.track["top"], "top_area": tarea, "bot_area": barea,
                                 "arm": math.dist(piv, bpos),
                                 "rest_deg": math.degrees(math.atan2(bpos[0] - piv[0], bpos[1] - piv[1]))})
                info["auto_locked"] = True
        if self.bot_prev is not None and prev_miss <= 3:
            n = 1 + prev_miss
            v = ((bpos[0] - self.bot_prev[0]) / n, (bpos[1] - self.bot_prev[1]) / n)
            self.bot_vel = (0.5 * self.bot_vel[0] + 0.5 * v[0], 0.5 * self.bot_vel[1] + 0.5 * v[1])
        else:
            self.bot_vel = (0.0, 0.0)
        self.bot_prev = bpos

        conf = max(0.0, min(1.0, 1.0 - bot_c["d"] / (self.p.get("sensitivity", 3.0) * used)))
        info.update(conf=round(conf, 3), d_bot=round(bot_c["d"], 2),
                    d_top=None if top_c is None else round(top_c["d"], 2),
                    peak=[None if tpeak is None else round(tpeak), None if bpeak is None else round(bpeak)])

        # stage 6: adapt the colour model to the pixels actually seen
        if self.p.get("adapt", True) and used == 1.0 and bpx is not None:
            hh = bpx[0] if tpx is None else np.concatenate([tpx[0], bpx[0]])
            cc = bpx[1] if tpx is None else np.concatenate([tpx[1], bpx[1]])
            if hh.size > 30:
                new = self._stats(hh, cc)
                r = self.p.get("adapt_rate", 0.02)
                with self.lock:
                    old = self.m
                    dh = ((new["h_mu"] - old["h_mu"] + 180) % 360) - 180
                    self.m = _regularise({
                        "h_mu": old["h_mu"] + r * dh,
                        "h_sd": (1 - r) * old["h_sd"] + r * (new["h_sd"] * 1.5 + 2),
                        "c_mu": (1 - r) * old["c_mu"] + r * new["c_mu"] * 0.9,
                        "c_sd": (1 - r) * old["c_sd"] + r * (new["c_sd"] * 1.5 + 4)})
        return [top_out, (bpos[0], bpos[1], barea)], mask, info

    # ------------------------------------------------------------------ learning from a click
    def learn_at(self, bgr, x, y, radius=40):
        """Region-grow from a clicked point (full-res px) in the normalised image; return its (hue, chroma) pixels."""
        H, W = bgr.shape[:2]
        x0, y0, x1, y1 = max(0, int(x) - radius), max(0, int(y) - radius), min(W, int(x) + radius), min(H, int(y) + radius)
        lab = cv2.cvtColor(self.normalise(bgr[y0:y1, x0:x1]), cv2.COLOR_BGR2LAB)
        a = lab[..., 1].astype(np.float32) - 128
        b = lab[..., 2].astype(np.float32) - 128
        sx, sy = int(x) - x0, int(y) - y0
        win = (slice(max(0, sy - 2), sy + 3), slice(max(0, sx - 2), sx + 3))
        sa, sb = float(np.median(a[win])), float(np.median(b[win]))
        if math.hypot(sa, sb) < 8:
            return None
        close = (np.hypot(a - sa, b - sb) < 14).astype(np.uint8)
        close = cv2.morphologyEx(close, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab_, st, _ = cv2.connectedComponentsWithStats(close)
        k = lab_[sy, sx]
        if k == 0 or st[k, 4] < 15:
            return None
        sel = lab_ == k
        return cv2.phase(a[sel], b[sel], angleInDegrees=True).ravel(), cv2.magnitude(a[sel], b[sel]).ravel()

    @staticmethod
    def _stats(h, c):
        h_mu, h_sd = _hue_stats(h)
        return {"h_mu": h_mu, "h_sd": h_sd, "c_mu": float(np.median(c)), "c_sd": float(c.std())}

    def fit_samples(self, h, c):
        st = self._stats(h, c)
        st["h_sd"] = st["h_sd"] * 1.5 + 2.0     # widen: one snapshot under-represents variation
        st["c_sd"] = st["c_sd"] * 1.5 + 4.0
        st["c_mu"] = st["c_mu"] * 0.9
        self.set_model(st)
        return self.model()
