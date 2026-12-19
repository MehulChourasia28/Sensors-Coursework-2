"""Rigid-rig tracker: once the pendulum is locked, follow it using its geometry.

Facts used:
  * The top marker is the pivot. It barely moves (the stand may shift a little), so it is
    tracked in a small window around its predicted position.
  * The distance pivot -> bottom marker (D) never changes. So the bottom marker must lie on a
    circle of radius D around the pivot. The band around that circle is unrolled into a strip
    (angle x radius) and the marker is found as the best-matching peak along the angle: a 1-D
    search, immune to anything that is not at distance D from the pivot.
  * Each marker's colour is learned when the rig is locked, and pixels are scored with a
    continuous likelihood (no hard threshold), so dim, blurred or half-hidden markers still win.
  * A constant-velocity model of the swing angle predicts where to look next, coasts through
    short occlusions and stops jumps onto distractors.

When the whole rig is lost, the full frame is searched for a disc with a bottom marker at
exactly distance D (re-acquisition). All coordinates are full-resolution frame pixels;
angles are degrees, 0 = straight down, positive = bottom marker to the right of the pivot.
"""
import math

import cv2
import numpy as np


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


class ColourModel:
    """Per-marker colour likelihood in CIELAB (a*, b*) polar form: hue (Gaussian) + chroma
    (one-sided: more saturated is fine). Lookup table over all 65 536 (a*, b*) pairs."""

    _hue = _chroma = None

    def __init__(self, h_mu, h_sd, c_mu, c_sd):
        if ColourModel._hue is None:
            ax = np.arange(256, dtype=np.float32) - 128.0
            A, B = np.meshgrid(ax, ax, indexing="ij")
            ColourModel._chroma = np.hypot(A, B).ravel()
            ColourModel._hue = (np.degrees(np.arctan2(B, A)) % 360.0).astype(np.float32).ravel()
        self.h_mu, self.h_sd, self.c_mu, self.c_sd = h_mu % 360.0, max(h_sd, 5.0), c_mu, max(c_sd, 8.0)
        dh = np.abs(self._hue - self.h_mu)
        dh = np.minimum(dh, 360.0 - dh) / self.h_sd
        dc = np.maximum(self.c_mu - self._chroma, 0) / self.c_sd
        lut = np.exp(-0.5 * (dh * dh + dc * dc)).astype(np.float32)
        lut[self._chroma < 8] = 0.0                     # grey: hue is meaningless
        self.lut = lut

    @classmethod
    def learn(cls, h, c, fallback):
        """From marker pixels' hue/chroma, widened (one frame under-represents variation)."""
        if h is None or h.size < 20:
            return fallback
        r = np.radians(h)
        s, co = float(np.sin(r).mean()), float(np.cos(r).mean())
        R = min(1.0, math.hypot(s, co))
        h_mu = math.degrees(math.atan2(s, co)) % 360.0
        h_sd = math.degrees(math.sqrt(max(0.0, -2 * math.log(max(R, 1e-9)))))
        # generous: the marker's colour shifts as it turns to the light, blurs, or the image levels change
        return cls(h_mu, max(h_sd * 1.5 + 3.0, 9.0), float(np.median(c)) * 0.7, max(float(c.std()) * 1.5 + 6.0, 12.0))

    @classmethod
    def combine(cls, anchor, adapted):
        """Likelihood = max(anchor, adapted): adapting can add tolerance but never lose the original."""
        m = cls.__new__(cls)
        m.h_mu, m.h_sd, m.c_mu, m.c_sd = adapted.h_mu, adapted.h_sd, adapted.c_mu, adapted.c_sd
        m.lut = np.maximum(anchor.lut, adapted.lut)
        return m

    def likelihood(self, bgr_norm, bgr_raw):
        """Per-pixel likelihood [0, 1] of being this marker. bgr_norm: auto-levelled image."""
        L, a, b = cv2.split(cv2.cvtColor(bgr_norm, cv2.COLOR_BGR2LAB))
        lik = self.lut[(a.astype(np.int32) << 8) | b]
        # dark pixels and pixels blown out to white have no usable colour
        c0, c1, c2 = cv2.split(bgr_raw)
        bad = cv2.compare(L, 15, cv2.CMP_LT) | cv2.compare(cv2.min(cv2.min(c0, c1), c2), 235, cv2.CMP_GE)
        lik[bad > 0] = 0.0
        return lik

    def hue_chroma(self, bgr_norm):
        _, a, b = cv2.split(cv2.cvtColor(bgr_norm, cv2.COLOR_BGR2LAB))
        idx = (a.astype(np.int32) << 8) | b
        return self._hue[idx], self._chroma[idx]


class RigTracker:
    """Tracks a locked rig. normalise(bgr) -> auto-levelled bgr (shared with the detector)."""

    COAST_S = 0.5          # keep predicting through occlusions this long (reported as not seen)
    NCC_NEAR = 0.2         # shape-match floor for weak candidates near the prediction
    NCC_FAR = 0.45         # ... and for any candidate after a long loss
    GLOBAL_AFTER_S = 1.5   # rig lost this long -> search the whole frame for it
    GIVE_UP_S = 8.0        # ... and after this long hand back to fresh acquisition

    def __init__(self, normalise, params, top, bot, generic_model, fps=60.0):
        """top, bot: (x, y) of the markers in the frame the rig was locked on."""
        self.norm, self.p, self.fps = normalise, params, fps
        self.generic = generic_model
        self.top_model = self.bot_model = generic_model
        self.top = np.array(top, float)            # smoothed pivot-marker position
        self.top_v = np.zeros(2)
        piv = self.pivot()
        self.D = math.dist(piv, bot)                # constant pivot -> bottom distance
        self.phi = math.degrees(math.atan2(bot[0] - piv[0], bot[1] - piv[1]))
        self.omega = 0.0                            # deg / frame
        self.top_r = 30.0                           # disc radius (px)
        self.hr, self.wa = 50.0, 24.0               # bottom marker extent: radial, tangential (px)
        self.top_mass0 = self.bot_score0 = None     # typical strengths, for confidence
        self.rest_deg = self.phi                   # no-wind angle: centre of the search range
        self.learned = False
        self.miss = self.top_miss = 0
        self.last = None
        self._want_peak = False

    def pivot(self, top=None):
        t = self.top if top is None else top
        off = self.p.get("pivot_offset") or [0, 0]
        return float(t[0] + off[0]), float(t[1] + off[1])

    # ------------------------------------------------------------------ learning
    def learn(self, bgr):
        """Learn colours, sizes and typical strengths from the current frame (rig in view)."""
        H, W = bgr.shape[:2]
        tx, ty = self.top
        piv = self.pivot()
        bx = piv[0] + self.D * math.sin(math.radians(self.phi))
        by = piv[1] + self.D * math.cos(math.radians(self.phi))
        out = {}
        for name, (cx, cy), rad in (("top", (tx, ty), 90), ("bot", (bx, by), 70)):
            x0, y0, x1, y1 = (max(0, int(cx - rad)), max(0, int(cy - rad)), min(W, int(cx + rad)), min(H, int(cy + rad)))
            raw = bgr[y0:y1, x0:x1]
            nrm = self.norm(raw)
            grown = self._grow(nrm, int(cx) - x0, int(cy) - y0)
            if grown is not None:                     # colour taken from the marker itself, whatever it is now
                sel, stats = grown
                hh, cc = self.generic.hue_chroma(nrm)
                model = ColourModel.learn(hh[sel], cc[sel], self.generic)
                # the grown patch may be only part of a shaded marker (lit side vs shadow side differ in hue):
                # alternately re-find the marker with the learned colour and re-learn from all of it, so the
                # colour covers the WHOLE marker and its size and centre are right
                px_, py_ = int(cx) - x0, int(cy) - y0
                for _ in range(3):
                    m = (model.likelihood(nrm, raw) > 0.35).astype(np.uint8)
                    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
                    k = lab[py_, px_] if 0 <= py_ < lab.shape[0] and 0 <= px_ < lab.shape[1] else 0
                    if not k or st[k, 4] < stats[4] or st[k, 2] >= raw.shape[1] - 2 or st[k, 3] >= raw.shape[0] - 2:
                        break                         # lost it, or spilled outside the marker window: keep last
                    grew = st[k, 4] > 1.05 * stats[4]
                    sel, stats = lab == k, st[k]
                    model = ColourModel.learn(hh[sel], cc[sel], model)
                    if not grew:
                        break
                out[name] = (model, sel, (x0, y0), stats)
                continue
            lik = self.generic.likelihood(nrm, raw)
            m = (lik > 0.35).astype(np.uint8)
            n, lab, st, cen = cv2.connectedComponentsWithStats(m)
            if n <= 1:
                return False
            k = min(range(1, n), key=lambda i: math.dist(cen[i], (cx - x0, cy - y0)) - 0.02 * st[i, 4])
            sel = lab == k
            if sel.sum() < 30:
                return False
            hh, cc = self.generic.hue_chroma(nrm)
            out[name] = (ColourModel.learn(hh[sel], cc[sel], self.generic), sel, (x0, y0), st[k])
        self.top_model, self.bot_model = out["top"][0], out["bot"][0]
        self._orig = {"top_model": self.top_model, "bot_model": self.bot_model}
        self._h_ref = {"top_model": self.top_model.h_mu, "bot_model": self.bot_model.h_mu}
        st = out["top"][3]
        self.top_r = max(8.0, 0.5 * math.sqrt(st[2] * st[3]))
        # bottom marker extent along the radius / along the arc
        sel, (x0, y0) = out["bot"][1], out["bot"][2]
        ys, xs = np.nonzero(sel)
        xs, ys = xs + x0 - piv[0], ys + y0 - piv[1]
        ur = np.array([math.sin(math.radians(self.phi)), math.cos(math.radians(self.phi))])
        rad = xs * ur[0] + ys * ur[1]
        tan = xs * ur[1] - ys * ur[0]
        self.hr = float(np.clip(np.percentile(rad, 95) - np.percentile(rad, 5), 8, 200))
        self.wa = float(np.clip(np.percentile(tan, 95) - np.percentile(tan, 5), 6, 120))
        self.learned = True
        self.top_mass0 = self.bot_score0 = None      # re-measured on the next frames
        return True

    @staticmethod
    def _grow(nrm, sx, sy):
        """Region of similar colour around (sx, sy) in an auto-levelled patch: (mask, cc-stats) or None.
        Must be clearly coloured, compact and marker-sized, else the caller falls back to the colour model."""
        h, w = nrm.shape[:2]
        if not (2 <= sx < w - 2 and 2 <= sy < h - 2):
            return None
        lab = cv2.cvtColor(nrm, cv2.COLOR_BGR2LAB)
        a = lab[..., 1].astype(np.float32) - 128
        b = lab[..., 2].astype(np.float32) - 128
        sa, sb = float(np.median(a[sy - 2:sy + 3, sx - 2:sx + 3])), float(np.median(b[sy - 2:sy + 3, sx - 2:sx + 3]))
        if math.hypot(sa, sb) < 8:                          # grey: not a coloured marker
            return None
        close = (np.hypot(a - sa, b - sb) < 12).astype(np.uint8)
        close = cv2.morphologyEx(close, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab_, st, _ = cv2.connectedComponentsWithStats(close)
        k = lab_[sy, sx]
        if k == 0:
            return None
        area, bw, bh = st[k, 4], st[k, 2], st[k, 3]
        if not (40 <= area <= 40000) or area < 0.35 * bw * bh or bw >= w - 2 or bh >= h - 2:
            return None                                     # too small/large, straggly, or spills out of the window
        return lab_ == k, st[k]

    # ------------------------------------------------------------------ top marker
    def _find_top(self, bgr, pred, search):
        H, W = bgr.shape[:2]
        r = self.top_r
        R = int(r * 1.6 + search)
        x0, y0, x1, y1 = max(0, int(pred[0] - R)), max(0, int(pred[1] - R)), min(W, int(pred[0] + R)), min(H, int(pred[1] + R))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        raw = bgr[y0:y1, x0:x1]
        lik = self.top_model.likelihood(self.norm(raw), raw)
        k = max(3, int(r * 1.2) | 1)
        sm = cv2.boxFilter(lik, -1, (k, k))               # disc-sized matched filter
        # prefer the peak nearest the prediction
        sg = max(search, 8.0)
        prior = np.outer(np.exp(-0.5 * ((np.arange(y0, y1) - pred[1]) / sg) ** 2),
                         np.exp(-0.5 * ((np.arange(x0, x1) - pred[0]) / sg) ** 2)).astype(np.float32)
        j = int(np.argmax(sm * (0.5 + 0.5 * prior)))
        py, px = divmod(j, sm.shape[1])
        if sm[py, px] < 0.2:
            return None
        # weighted centroid of the disc around that peak
        cr = int(r * 1.35)
        ya, yb, xa, xb = max(0, py - cr), min(lik.shape[0], py + cr + 1), max(0, px - cr), min(lik.shape[1], px + cr + 1)
        w = lik[ya:yb, xa:xb].copy()
        w[w < 0.3] = 0
        M = cv2.moments(w)
        mass = float(M["m00"])
        if mass <= 0:
            return None
        cx, cy = M["m10"] / mass + xa + x0, M["m01"] / mass + ya + y0
        peak = self._peak(raw[ya:yb, xa:xb], w) if self._want_peak else None
        return (cx, cy), mass, peak

    # ------------------------------------------------------------------ bottom marker (arc search)
    def _grid(self):
        """Angle grid (~1 px apart along the arc) with cached sin/cos; rebuilt if D changes."""
        if getattr(self, "_grid_D", None) is None or abs(self._grid_D - self.D) > 0.02 * self.D:
            step = math.degrees(1.0 / self.D)
            self._g_phi = np.arange(-120.0, 120.0 + step, step, dtype=np.float32)
            rad = np.radians(self._g_phi)
            self._g_sin, self._g_cos = np.sin(rad).astype(np.float32), np.cos(rad).astype(np.float32)
            self._grid_D = self.D
        return self._g_phi, self._g_sin, self._g_cos

    def _arc_profile(self, bgr, piv, phi_lo, phi_hi):
        """Unroll the band |r - D| < hr around the pivot; return (angles, score per angle, maps)."""
        D, hr = self.D, self.hr
        margin = max(8.0, 0.5 * hr)
        r_in, r_out = D - hr / 2 - margin, D + hr / 2 + margin
        g_phi, g_sin, g_cos = self._grid()
        a, b = np.searchsorted(g_phi, [max(phi_lo, -120.0), min(phi_hi, 120.0)])
        phis, sn, cs = g_phi[a:b], g_sin[a:b], g_cos[a:b]
        rs = np.arange(r_in, r_out, 1.0, dtype=np.float32)
        mx = piv[0] + np.outer(rs, sn)
        my = piv[1] + np.outer(rs, cs)
        raw = cv2.remap(bgr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        lik = self.bot_model.likelihood(self.norm(raw), raw)
        inner = (rs >= D - hr / 2) & (rs <= D + hr / 2)
        col_in = lik[inner].mean(axis=0)
        col_out = lik[~inner].mean(axis=0) if (~inner).any() else np.zeros_like(col_in)
        w = max(3, int(self.wa * 0.8))
        k = np.ones(w, np.float32) / w
        s_in = np.convolve(col_in, k, mode="same")
        s_out = np.convolve(col_out, k, mode="same")
        score = s_in - 0.7 * s_out          # centre-surround across the radius: big orange areas lose
        return phis, score, cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)

    def _ncc(self, gray, j):
        """Shape check: normalised cross-correlation of the strip around column j with the marker's
        learned strip patch (tab + the white arm above it). Rotation-free: in the unrolled strip the
        arm is always radial. Returns None if no template yet or the window leaves the strip."""
        t = getattr(self, "_tmpl", None)
        if t is None:
            return None
        th, tw = t.shape
        rows = min(th, gray.shape[0])
        x0 = j - tw // 2 - 3
        if x0 < 0 or x0 + tw + 6 > gray.shape[1]:
            return None
        win = gray[:rows, x0:x0 + tw + 6]
        res = cv2.matchTemplate(win, t[:rows], cv2.TM_CCOEFF_NORMED)
        return float(res.max())

    def _blend_tmpl(self, gray, j):
        old = self._tmpl
        self._learn_tmpl(gray, j)
        if old is not None and self._tmpl.shape == old.shape:
            self._tmpl = cv2.addWeighted(old, 0.8, self._tmpl, 0.2, 0)

    def _sanity_check(self, bgr, piv, strength, ncc_cur):
        """Every few frames, scan the whole arc: if something clearly more marker-like (colour AND shape)
        sits elsewhere, twice in a row, move there. Recovers from ever following the wrong thing."""
        if getattr(self, "_tmpl", None) is None:
            return
        max_sw = self.p.get("max_swing_deg", 60)
        pad = math.degrees((self.wa + 40) / self.D)
        phis, score, gray = self._arc_profile(bgr, piv, self.rest_deg - max_sw - 10 - pad, self.rest_deg + max_sw + 10 + pad)
        if len(phis) < 3:
            return
        far = np.abs(((phis - self.phi + 180) % 360) - 180) > 6.0
        if not far.any():
            return
        j = int(np.argmax(np.where(far, score, -1e9)))
        s_alt = float(score[j]) / self.bot_score0
        n_alt = self._ncc(gray, j)
        better = (n_alt is not None and n_alt >= 0.4 and s_alt >= 1.5 * max(strength, 0.1)
                  and n_alt >= (ncc_cur if ncc_cur is not None else 0.0) + 0.2)
        if not better:
            self._switch = None
            return
        prev = getattr(self, "_switch", None)
        if prev is not None and abs(_wrap(float(phis[j]) - prev)) < 6.0:
            self.phi, self.omega, self.good_run, self._switch = float(phis[j]), 0.0, 0, None
        else:
            self._switch = float(phis[j])

    def _learn_tmpl(self, gray, j):
        tw = int(self.wa + 32)
        x0 = j - tw // 2
        if x0 >= 0 and x0 + tw <= gray.shape[1]:
            self._tmpl = gray[:, x0:x0 + tw].copy()

    def _refine_bottom(self, bgr, piv, phi):
        """Weighted centroid of the bottom marker near the arc point at angle phi."""
        H, W = bgr.shape[:2]
        cx = piv[0] + self.D * math.sin(math.radians(phi))
        cy = piv[1] + self.D * math.cos(math.radians(phi))
        R = int(0.5 * max(self.hr, self.wa) + 12)
        x0, y0, x1, y1 = max(0, int(cx - R)), max(0, int(cy - R)), min(W, int(cx + R)), min(H, int(cy + R))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        raw = bgr[y0:y1, x0:x1]
        w = self.bot_model.likelihood(self.norm(raw), raw)
        w[w < 0.3] = 0
        # keep only the blob containing (or nearest to) the arc point
        m = (w > 0).astype(np.uint8)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        if n <= 1:
            return None
        k = min(range(1, n), key=lambda i: math.dist(cen[i], (cx - x0, cy - y0)) - 0.05 * st[i, 4])
        w[lab != k] = 0
        M = cv2.moments(w)
        if M["m00"] <= 0:
            return None
        bx, by = M["m10"] / M["m00"] + x0, M["m01"] / M["m00"] + y0
        peak = self._peak(raw, w) if self._want_peak else None
        return (bx, by), float(st[k, 4]), peak

    def _adapt_colours(self, bgr, piv, bot, top_seen):
        """Blend each marker's colour model toward its current pixels (bounded drift)."""
        H, W = bgr.shape[:2]
        jobs = [("bot_model", bot, 0.5 * max(self.hr, self.wa) + 6)]
        if top_seen:
            jobs.append(("top_model", (float(self.top[0]), float(self.top[1])), self.top_r * 1.1))
        for attr, (cx, cy), R in jobs:
            x0, y0, x1, y1 = max(0, int(cx - R)), max(0, int(cy - R)), min(W, int(cx + R)), min(H, int(cy + R))
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            raw = bgr[y0:y1, x0:x1]
            nrm = self.norm(raw)
            model = getattr(self, attr)
            sel = model.likelihood(nrm, raw) > 0.15
            if sel.sum() < 20:
                continue
            hh, cc = model.hue_chroma(nrm)
            new = ColourModel.learn(hh[sel], cc[sel], model)
            if new is model:
                continue
            dh = _wrap(new.h_mu - model.h_mu)
            h_mu = model.h_mu + 0.3 * dh
            ref = self._h_ref[attr]                   # never drift more than 12 deg from the original colour
            h_mu = ref + max(-12.0, min(12.0, _wrap(h_mu - ref)))
            c_mu = max(10.0, 0.7 * model.c_mu + 0.3 * new.c_mu)
            adapted = ColourModel(h_mu, max(model.h_sd, 9.0), c_mu, max(model.c_sd, 12.0))
            setattr(self, attr, ColourModel.combine(self._orig[attr], adapted))

    @staticmethod
    def _peak(raw, w):
        """Raw brightness of the marker (95th percentile of the brightest channel), for exposure."""
        sel = w > 0
        return float(np.percentile(raw.max(axis=2)[sel], 95)) if sel.any() else None

    # ------------------------------------------------------------------ per frame
    def track(self, bgr):
        """Returns (pts or None, info). pts = [(top_x, top_y, top_area), (bot_x, bot_y, bot_area)]."""
        if not self.learned and not self.learn(bgr):
            self.miss += 1
            return None, {"state": "learning", "miss": self.miss}
        max_sw = self.p.get("max_swing_deg", 60)
        rest = self.rest_deg
        lost_s = self.miss / self.fps
        self._n = getattr(self, "_n", 0) + 1
        self._want_peak = self._n % 15 == 0          # marker brightness for the exposure assist: ~4x/s is plenty

        # 1. top marker (pivot): small window around the prediction, wider while lost
        pred_top = self.top + self.top_v
        search = 12 + 6 * min(self.top_miss, 20)
        t = self._find_top(bgr, pred_top, search)
        top_seen = False
        if t is not None:
            (cx, cy), mass, tpeak = t
            if self.top_mass0 is None:
                self.top_mass0 = mass
            tconf = mass / max(self.top_mass0, 1e-6)
            if tconf > 0.3:
                top_seen = True
                new = np.array([cx, cy])
                jump = np.linalg.norm(new - self.top)
                # a fully visible disc is trusted more; half-hidden ones bias the centroid
                a = 0.35 if tconf > 0.65 else 0.08
                if jump > 3 * self.top_r:          # implausible jump for a pivot: ignore
                    top_seen = False
                else:
                    v_new = new - self.top
                    self.top = self.top + a * (new - self.top)
                    self.top_v = 0.7 * self.top_v + 0.3 * a * v_new
                    self.top_mass0 = max(1.0, 0.97 * self.top_mass0 + 0.03 * mass)   # follow changing clarity
        if not top_seen:
            self.top_miss += 1
            self.top_v *= 0.5
        else:
            self.top_miss = 0
        piv = self.pivot()

        # 2. bottom marker on the arc of radius D
        pred_phi = self.phi + self.omega * (1 + min(self.miss, 10))
        gate = 6.0 + 2.5 * abs(self.omega) + 4.0 * min(self.miss, 15)
        if self.miss == 0 and self.bot_score0 is not None:   # tracking: only the arc segment near the prediction
            half = gate + math.degrees(self.wa / self.D) + 3.0
            lo, hi = pred_phi - half, pred_phi + half
        else:                                                  # lost / first frame: the whole swing range
            pad = math.degrees((self.wa + 40) / self.D)       # + room for the shape check at the ends
            lo, hi = rest - max_sw - 10 - pad, rest + max_sw + 10 + pad
        phis, score, gray = self._arc_profile(bgr, piv, lo, hi)
        if len(phis) < 3:
            self.miss += 1
            return None, {"top_seen": top_seen, "locked": True, "relax": 1.0, "candidates": 0, "miss": self.miss}
        if self.bot_score0 is None:
            j0 = int(np.argmax(score))
            self.bot_score0 = max(float(score[j0]), 0.05)
        s0 = self.bot_score0
        # candidate peaks: local maxima above a fraction of the typical marker strength
        is_peak = np.r_[False, (score[1:-1] >= score[:-2]) & (score[1:-1] >= score[2:]), False]
        cand = np.nonzero(is_peak & (score > 0.15 * s0))[0]
        best, best_cost, best_ncc = None, 1e9, None
        for j in cand:
            dphi = abs(_wrap(phis[j] - pred_phi))
            strength = score[j] / s0
            ncc = self._ncc(gray, j)
            if lost_s < self.COAST_S:
                if dphi > gate:
                    continue
                if ncc is not None and (ncc < -0.1 or (strength < 0.5 and ncc < self.NCC_NEAR)):
                    continue                        # wrong shape (or weak and doubtful shape)
                cost = -strength + 0.5 * (dphi / gate) ** 2
            else:                                   # lost a while: anywhere on the arc, strong AND right shape
                if strength < 0.15:
                    continue
                if getattr(self, "_tmpl", None) is not None:
                    n_ = -1.0 if ncc is None else ncc
                    # colour and shape vouch for each other: either strong alone, or both moderate
                    if not ((strength >= 0.3 and n_ >= 0.2) or strength >= 0.6 or n_ >= 0.6):
                        continue
                cost = -strength + 0.1 * (dphi / (2 * max_sw)) ** 2
            if ncc is not None:
                cost -= 0.5 * ncc
            if cost < best_cost:
                best, best_cost, best_ncc = j, cost, ncc
        info = {"top_seen": top_seen, "candidates": int(len(cand)), "relax": 1.0, "locked": True,
                "ncc": None if best_ncc is None else round(best_ncc, 2)}
        # after a long loss, a far-away candidate must show up twice in a row before it is believed
        if best is not None and lost_s >= self.COAST_S:
            pf = float(phis[best])
            pend = getattr(self, "_pending", None)
            if pend is not None and abs(_wrap(pf - pend[0])) < 8.0 + 4.0 * pend[1]:
                self._pending = (pf, pend[1] + 1)
            else:
                self._pending = (pf, 1)
            if self._pending[1] < 2:
                best = None
                info["state"] = "confirming"
        else:
            self._pending = None
        res = None
        if best is not None:
            res = self._refine_bottom(bgr, piv, float(phis[best]))
        if res is not None:
            (bx, by), barea, bpeak = res
            r = math.dist(piv, (bx, by))
            if abs(r - self.D) > max(10.0, 0.15 * self.D):     # rigid arm: centroid must be on the circle
                res = None
        if res is None:
            self.miss += 1
            self.good_run = 0
            self.omega *= 0.8
            self.phi += self.omega
            info["miss"] = self.miss
            info["state"] = "coasting" if self.miss / self.fps < self.COAST_S else "searching"
            return None, info

        phi_m = math.degrees(math.atan2(bx - piv[0], by - piv[1]))
        n = 1 + min(self.miss, 10)
        om_new = _wrap(phi_m - self.phi) / n if self.miss <= 10 else 0.0
        self.omega = 0.5 * self.omega + 0.5 * om_new
        self.phi = phi_m
        self.miss = 0
        strength = float(score[best]) / s0
        if getattr(self, "_tmpl", None) is None and strength > 0.8 and top_seen:
            self._learn_tmpl(gray, best)            # learn the marker's shape on a clean, confident frame
        self.good_run = getattr(self, "good_run", 0) + 1
        # only learn from frames we can trust: pivot seen, right shape, reasonable colour
        trusted = top_seen and best_ncc is not None and best_ncc >= 0.3 and strength >= 0.3
        if self.good_run >= 10 and trusted:
            # conditions change (haze, glass, light): let "normal" follow what the marker looks like now
            self.bot_score0 = max(0.05, 0.97 * self.bot_score0 + 0.03 * float(score[best]))
            if strength > 0.5:
                r = math.dist(piv, (bx, by))        # refine D slowly, from good frames only
                self.D = 0.995 * self.D + 0.005 * r
            self._trusted_n = getattr(self, "_trusted_n", 0) + 1
            if self._trusted_n % 30 == 0:           # ~2x/s: re-learn the colours from the markers themselves
                self._adapt_colours(bgr, piv, (bx, by), top_seen)
            if self._trusted_n % 60 == 0 and best_ncc >= 0.5:   # slowly refresh the shape template
                self._blend_tmpl(gray, best)
        if self._n % 10 == 0:
            self._sanity_check(bgr, piv, strength, best_ncc)
        if self._want_peak:                          # keep the last measured brightness between updates
            self._peaks = [tpeak if top_seen else None, bpeak]
        info.update(conf=round(min(1.0, strength), 3), state="tracking",
                    peak=list(getattr(self, "_peaks", [None, None])))
        self.last = ((float(self.top[0]), float(self.top[1]), math.pi * self.top_r ** 2), (bx, by, barea))
        return [self.last[0], self.last[1]], info

    # ------------------------------------------------------------------ global re-acquisition
    def reacquire(self, bgr, scale=4):
        """Rig lost: look for a disc anywhere with a bottom marker at distance D. Moves the rig there."""
        H, W = bgr.shape[:2]
        small = cv2.resize(cv2.resize(bgr, (W // 2, H // 2), interpolation=cv2.INTER_LINEAR),
                           (W // scale, H // scale), interpolation=cv2.INTER_LINEAR)
        lik = self.top_model.likelihood(self.norm(small), small)
        k = max(3, int(self.top_r * 1.2 / scale) | 1)
        sm = cv2.boxFilter(lik, -1, (k, k))
        found = []
        for _ in range(4):                                   # up to 4 disc candidates, strongest first
            j = int(np.argmax(sm))
            py, px = divmod(j, sm.shape[1])
            if sm[py, px] < 0.35:
                break
            found.append((px * scale + scale / 2, py * scale + scale / 2))
            cv2.circle(sm, (px, py), int(self.top_r * 2 / scale) + 2, 0, -1)
        max_sw = self.p.get("max_swing_deg", 60)
        rest = self.rest_deg
        for cand in found:
            t = self._find_top(bgr, np.array(cand), 6)
            if t is None or t[1] < 0.5 * (self.top_mass0 or t[1]):
                continue
            piv = self.pivot(np.array(t[0]))
            phis, score, gray = self._arc_profile(bgr, piv, rest - max_sw - 10, rest + max_sw + 10)
            j = int(np.argmax(score))
            if score[j] < 0.6 * (self.bot_score0 or 0.05):
                continue
            ncc = self._ncc(gray, j)
            if ncc is not None and ncc < self.NCC_FAR:
                continue
            res = self._refine_bottom(bgr, piv, float(phis[j]))
            if res is None or abs(math.dist(piv, res[0]) - self.D) > max(10.0, 0.15 * self.D):
                continue
            self.top, self.top_v = np.array(t[0], float), np.zeros(2)
            self.phi, self.omega, self.miss, self.top_miss = float(phis[j]), 0.0, 0, 0
            return True
        return False
