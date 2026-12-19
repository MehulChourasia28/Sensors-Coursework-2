#!/usr/bin/env python3
"""Fit the angle -> speed calibration (windsensor/speed_model.py) to tunnel ground truth.

usage: python3 tools/calibrate_ground_truth.py <out.json> <student.csv> <vdas.csv> <recording dir> [<student> <vdas> <rec> ...]

One or more runs are fitted together. Per run, as the live system does it:
  * the angle is corrected for the camera's view (speed_model.ViewCorrection, k fitted from the run),
  * the zero is the rest angle in the first 2 s of the recording (= pressing Zero before the wind starts),
  * features are causal (past frames only).
The loss targets the sensor's design range (ground truth 2-10 m/s, weight 1; elsewhere 0.3). The tunnel's
reference reads pressure in whole pascals, so below ~1.35 m/s it reads 0 or 1.29: those samples
only say "speed <= 1.35" and are penalised only if we predict above that.
Model size / window are chosen by leave-one-run-out validation when there are >= 2 runs
(otherwise time-blocked 5-fold).
"""
import csv
import glob
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # repository root
import align_ground_truth as A
from windsensor.speed_model import speed as model_speed

SG_S = 0.15       # derivative fit span (s)
WINDOW_S = 0.75   # averaging window (s)
BAND = (2.0, 10.0)
FLOOR = 1.35


def causal_coeffs(tv, thv, sg_s=SG_S):
    """Per frame: quadratic fit to the last sg_s seconds -> (value, slope, 2*curvature) at the newest frame."""
    out = np.full((len(tv), 3), np.nan)
    j = 0
    for i in range(len(tv)):
        while tv[j] < tv[i] - sg_s:
            j += 1
        if i - j + 1 < 5:
            out[i] = (thv[i], 0.0, 0.0)
            continue
        c2, c1, c0 = np.polyfit(tv[j:i + 1] - tv[i], thv[j:i + 1], 2)
        out[i] = (c0, c1, 2.0 * c2)
    return out


def window_means(tv, C, T, W=WINDOW_S):
    cs = np.vstack([np.zeros(3), np.cumsum(C, axis=0)])
    a = np.searchsorted(tv, T - W)
    b = np.maximum(np.searchsorted(tv, T, side="right"), a + 1)
    return (cs[b] - cs[a]) / (b - a)[:, None]


def build(K, u_max):
    knots = np.linspace(0.0, u_max, K + 1)

    def params(p):
        vals = np.r_[0.0, np.cumsum(np.abs(p[3:]) * np.diff(knots))]   # monotone: speed never falls with angle
        return {"offset_deg": float(p[0]), "A1": float(p[1]), "A2": float(p[2]),
                "knots_u": knots.tolist(), "vals": vals.tolist()}

    def predict(p, Mw, zero):
        prm = params(p)
        eq = Mw[:, 0] + prm["A1"] * Mw[:, 1] + prm["A2"] * Mw[:, 2]
        return np.array([model_speed(prm, e - zero) for e in eq])

    p0 = np.r_[2.0, -0.07, 0.025, np.full(K, 10.0)]
    bounds = (np.r_[-5, -1, -0.1, np.zeros(K)], np.r_[15, 1, 0.1, np.full(K, 80)])
    return params, predict, p0, bounds


def view_k(dx, dy):
    """Robust batch version of speed_model.ViewCorrection: fit dy^2 + A dx^2 = B."""
    X = np.c_[dx ** 2, -np.ones_like(dx)]
    yv, w = -dy ** 2, np.ones(len(dx))
    for _ in range(5):
        s = np.linalg.lstsq(X * w[:, None], yv * w, rcond=None)[0]
        r = X @ s - yv
        w = 1 / np.maximum(1, np.abs(r) / (2 * 1.4826 * np.median(np.abs(r))))
    return 1 / math.sqrt(s[0])


def load_run(student, vdas, rec_dir, W):
    rows = []
    for p in sorted(glob.glob(os.path.join(rec_dir, "part*.csv"))):
        rows += [r for r in csv.DictReader(open(p)) if r["top_x"] not in ("", "nan")]
    tv = np.array([A._t(r["uk_time"]) for r in rows])
    a = np.array([[float(r[k]) for k in ("top_x", "top_y", "bot_x", "bot_y")] for r in rows])
    dx, dy = a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
    k = view_k(dx, dy)
    th = np.degrees(np.arctan2(dx / k, dy))
    tl, vl = A.load_tunnel(student)
    tg, vg = A.load_tunnel(vdas)
    tp, vp = A.load_sent(tl.min() - 60, tl.max() + 60)
    d, _ = A.clock_offset(tl, vl, tp, vp)
    T = tg - d
    ins = (T >= tv[0] + 1.5) & (T <= tv[-1])
    T, y = T[ins], vg[ins]
    C = causal_coeffs(tv, th)
    return {"tv": tv, "C": C, "T": T, "y": y, "Mw": window_means(tv, C, T, W), "k": k,
            "zero": float(np.median(th[tv < tv[0] + 2.0])), "offset_ms": d * 1000, "name": rec_dir}


def resid(pred, y):
    w = np.where((y >= BAND[0]) & (y <= BAND[1]), 1.0, 0.3)
    return w * np.where(y <= FLOOR, np.maximum(0.0, pred - FLOOR), pred - y)


def band_mse(pred, y):
    m = (y >= BAND[0]) & (y <= BAND[1])
    return float(np.mean((pred[m] - y[m]) ** 2))


def main():
    out, args = sys.argv[1], sys.argv[2:]
    triplets = [args[i:i + 3] for i in range(0, len(args), 3)]
    u_max = 1.05 * math.sqrt(math.tan(math.radians(75)))

    def fit(K, runs):
        params, predict, p0, bounds = build(K, u_max)
        r = least_squares(lambda p: np.concatenate([resid(predict(p, d["Mw"], d["zero"]), d["y"]) for d in runs]),
                          p0, bounds=bounds)
        return r.x, params, predict

    best = None
    for W in (0.5, 0.75, 1.0):
        runs = [load_run(*t, W) for t in triplets]
        for K in (5, 6, 7):
            if len(runs) >= 2:                                 # leave one run out
                errs = []
                for i, d in enumerate(runs):
                    p, _, predict = fit(K, runs[:i] + runs[i + 1:])
                    errs.append(band_mse(predict(p, d["Mw"], d["zero"]), d["y"]))
                cv = float(np.mean(errs))
            else:                                              # time-blocked 5-fold within the run
                d, n = runs[0], len(runs[0]["y"])
                pr = np.zeros(n)
                for f in range(5):
                    te = np.zeros(n, bool)
                    te[f * n // 5:(f + 1) * n // 5] = True
                    sub = dict(d, Mw=d["Mw"][~te], y=d["y"][~te])
                    p, _, predict = fit(K, [sub])
                    pr[te] = predict(p, d["Mw"][te], d["zero"])
                cv = band_mse(pr, d["y"])
            print(f"  window {W:.2f} s, {K} segments: validated band MSE {cv:.4f} (RMSE {math.sqrt(cv):.3f} m/s)")
            if best is None or cv < best[0]:
                best = (cv, K, W, runs)
    cv, K, W, runs = best
    p, params, predict = fit(K, runs)
    prm = params(p)
    fits = [band_mse(predict(p, d["Mw"], d["zero"]), d["y"]) for d in runs]
    w0 = 1 / math.sqrt(prm["A2"]) if prm["A2"] > 0 else float("nan")
    prm.update({"sg_s": SG_S, "window_s": W, "rms": round(math.sqrt(cv), 4), "cv_band_mse": round(cv, 5),
                "fit_band_mse": [round(f, 5) for f in fits], "segments": K, "band_mps": list(BAND),
                "runs": [{"rec": d["name"], "view_k": round(d["k"], 4), "zero_deg": round(d["zero"], 4),
                          "clock_offset_ms": round(d["offset_ms"])} for d in runs],
                "natural_freq_hz": round(w0 / 2 / math.pi, 3)})
    json.dump(prm, open(out, "w"), indent=2)
    print(f"chosen window {W} s, {K} segments: validated band MSE {cv:.4f}; in-sample band MSE per run "
          f"{', '.join(f'{f:.4f}' for f in fits)}; offset {prm['offset_deg']:.2f} deg, A1 {prm['A1']:.4f}, "
          f"A2 {prm['A2']:.4f} -> {out}")


if __name__ == "__main__":
    main()
