"""Find the two markers with no clicks, so their colour can be taught automatically.

Lighting changes the markers' colour a lot (room light: bright orange, hue ~60; backlit tunnel:
dull red-brown, hue ~40), so a fixed colour model needs re-teaching every session. Instead of a
colour, this uses the rig's SHAPE, which does not depend on lighting or camera distance:
    gap (pivot -> tab)  / sqrt(ball area)  ~ 4.5      (run 2: 4.55, run 3: 4.6)
    tab area / ball area                   ~ 0.5      (run 2: 0.50, run 3: 0.54)
    the tab hangs below the ball (wind off while setting up), both are a similar warm colour.
Warm blobs are found over a sweep of hue windows and saturation thresholds (so any lighting
works), and the pair that best matches this shape wins. The caller then teaches the colour at
the two centres exactly as two clicks would.
"""
import math

import cv2
import numpy as np

SCALE = 4                      # work at 1/4 resolution (fast: ~50 ms on the Pi 5)
GAP_RATIO = 4.5                # defaults; refined from the saved rig profile when there is one
AREA_RATIO = 0.5


def rig_ratios(profile):
    """Scale-free shape of a saved rig profile (span, top_area, bot_area in full-res px)."""
    try:
        g, a = profile["span"] / math.sqrt(profile["top_area"]), profile["bot_area"] / profile["top_area"]
    except (TypeError, KeyError, ZeroDivisionError):
        return GAP_RATIO, AREA_RATIO
    if not (3.8 < g < 5.4 and 0.3 < a < 0.8):      # a saved junk profile must not steer the search
        return GAP_RATIO, AREA_RATIO
    return g, a


def _blobs(mask, C, H):
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
    Hh, Ww = mask.shape
    tot = Hh * Ww
    out = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if not (0.0002 * tot <= a <= 0.03 * tot) or a / float(w * h) < 0.35:
            continue
        if x <= 1 or y <= 1 or x + w >= Ww - 1 or y + h >= Hh - 1:      # cut off by the frame edge
            continue
        sel = lab[y:y + h, x:x + w] == i
        hh = np.radians(H[y:y + h, x:x + w][sel])
        hue = math.degrees(math.atan2(np.sin(hh).mean(), np.cos(hh).mean()))
        if not 20.0 <= hue <= 75.0:                                       # orange / red-brown only
            continue
        chroma = float(C[y:y + h, x:x + w][sel].mean())
        # how much it stands out: chroma vs a ring of background around it
        m = max(w, h)
        X0, Y0, X1, Y1 = max(0, x - m), max(0, y - m), min(Ww, x + w + m), min(Hh, y + h + m)
        ring = C[Y0:Y1, X0:X1][lab[Y0:Y1, X0:X1] != i]
        bg = float(np.median(ring)) if ring.size else chroma
        out.append({"c": (float(cen[i][0]), float(cen[i][1])), "a": float(a), "chroma": chroma, "hue": hue,
                    "contrast": chroma / max(bg, 2.0), "aspect": max(w, h) / max(1.0, min(w, h))})
    return out


def find_markers(bgr, profile=None, max_tilt_deg=25.0):
    """Returns ((top_x, top_y), (bot_x, bot_y), score, info) in full-res px, or None."""
    gap_r, area_r = rig_ratios(profile)
    H0, W0 = bgr.shape[:2]
    small = cv2.resize(bgr, (W0 // SCALE, H0 // SCALE), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128.0, lab[..., 2] - 128.0
    C = np.hypot(a, b)
    H = np.degrees(np.arctan2(b, a))
    best = None
    seen = []
    for h0 in range(15, 85, 7):
        dh = np.abs((H - h0 + 180.0) % 360.0 - 180.0)
        for cthr in (8, 12, 17, 24, 33, 45):
            mask = ((dh < 16) & (C > cthr)).astype(np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            bl = _blobs(mask, C, H)
            if len(bl) < 2 or len(bl) > 40:
                continue
            for t in bl:
                for u in bl:
                    if u is t:
                        continue
                    dx, dy = u["c"][0] - t["c"][0], u["c"][1] - t["c"][1]
                    if dy <= 0:
                        continue
                    tilt = math.degrees(math.atan2(abs(dx), dy))
                    if tilt > max_tilt_deg:
                        continue
                    gap = math.hypot(dx, dy) / math.sqrt(t["a"])
                    ar = u["a"] / t["a"]
                    e_gap = math.log(gap / gap_r)
                    e_area = math.log(ar / area_r)
                    if abs(e_gap) > 0.35 or abs(e_area) > 1.0:
                        continue
                    dhue = abs((t["hue"] - u["hue"] + 180.0) % 360.0 - 180.0)
                    # cost: shape match dominates; then colour similarity, round ball, vertical, saturated
                    cost = (6.0 * e_gap ** 2 + 1.0 * e_area ** 2 + (dhue / 25.0) ** 2
                            + 0.3 * (t["aspect"] - 1.0) ** 2 + (tilt / max_tilt_deg) ** 2
                            - 0.5 * math.log(min(t["contrast"], u["contrast"], 6.0)))
                    if best is None or cost < best[0]:
                        best = (cost, t, u, h0, cthr)
    if best is None:
        return None
    cost, t, u, h0, cthr = best
    f = float(SCALE)
    top = ((t["c"][0] + 0.5) * f - 0.5, (t["c"][1] + 0.5) * f - 0.5)
    bot = ((u["c"][0] + 0.5) * f - 0.5, (u["c"][1] + 0.5) * f - 0.5)
    return top, bot, cost, {"hue": round(t["hue"], 1), "hue_window": h0, "chroma_thr": cthr,
                            "top_area": t["a"] * f * f, "bot_area": u["a"] * f * f}
