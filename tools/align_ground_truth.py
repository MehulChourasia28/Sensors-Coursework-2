#!/usr/bin/env python3
"""Align tunnel ground truth with this Pi's recordings.

The tunnel PC logs (on its own clock):
    *_student.csv   the speed lines it received from our USB stream
    *_vdas.csv      its ground-truth air speed
This Pi logs (on its clock):
    stream_logs/stream_<date>_<hour>.csv            every line we sent (uk_time, speed, uncertainty)
    recordings/rec_<...>/partNNN.csv                 every video frame (uk_time, raw angle, marker positions)

1. Clock offset: the received values are exactly the values we sent, so sliding the tunnel PC's
   received series against our sent series and minimising the mismatch gives the offset between
   the two clocks (plus the small serial delay).
2. Every ground-truth sample is moved onto the Pi clock and paired with the angle measured by the
   camera at that instant (interpolated between video frames).
3. Independent check: the ground-truth speed and the measured angle are cross-correlated; with a
   correct alignment the best lag is ~0.

Sent lines are read from data/stream_logs/ (published runs) and logs/stream/ (new runs on the Pi).

usage: python3 tools/align_ground_truth.py <student.csv> <vdas.csv> <recording dir> [out.csv]
"""
import csv
import glob
import math
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STREAM_DIRS = (os.path.join(ROOT, "data", "stream_logs"), os.path.join(ROOT, "logs", "stream"))


def _t(iso):
    return datetime.fromisoformat(iso).timestamp()


def load_tunnel(path):
    rows = list(csv.DictReader(open(path)))
    return np.array([float(r["timestamp_epoch"]) for r in rows]), np.array([float(r["value_raw_mps"]) for r in rows])


def load_sent(t0, t1):
    """Our sent lines between t0 and t1 (Pi clock), from the hourly stream logs."""
    ts, vs = [], []
    paths = {os.path.basename(p): p for d in STREAM_DIRS for p in glob.glob(os.path.join(d, "stream_*.csv"))}
    for _, path in sorted(paths.items()):
        for r in csv.DictReader(open(path)):
            t = _t(r["uk_time"])
            if t0 <= t <= t1:
                ts.append(t)
                vs.append(float(r["speed_ms"]))
    return np.array(ts), np.array(vs)


def load_video(rec_dir):
    ts, th, fr = [], [], []
    for part in sorted(glob.glob(os.path.join(rec_dir, "part*.csv"))):
        for r in csv.DictReader(open(part)):
            ts.append(_t(r["uk_time"]))
            th.append(float(r["theta_raw_deg"]) if r["theta_raw_deg"] else np.nan)
            fr.append(int(r["frame"]))
    return np.array(ts), np.array(th), np.array(fr)


def clock_offset(t_lap, v_lap, t_pi, v_pi, search=30.0):
    """Offset d such that a value sent at Pi time t is received at laptop time t + d."""
    # the tunnel PC reads the port in bursts (many lines share one timestamp): keep the first of each
    _, first = np.unique(t_lap, return_index=True)
    t_lap, v_lap = t_lap[first], v_lap[first]

    def cost(d):
        v = np.interp(t_lap - d, t_pi, v_pi, left=np.nan, right=np.nan)
        ok = ~np.isnan(v)
        return np.mean(np.abs(v[ok] - v_lap[ok])) if ok.sum() > 0.5 * len(v_lap) else np.inf

    coarse = np.arange(-search, search, 0.05)
    d0 = coarse[int(np.argmin([cost(d) for d in coarse]))]
    fine = np.arange(d0 - 0.1, d0 + 0.1, 0.001)
    costs = [cost(d) for d in fine]
    return float(fine[int(np.argmin(costs))]), float(min(costs))


def main():
    student, vdas, rec_dir = sys.argv[1:4]
    out = sys.argv[4] if len(sys.argv) > 4 else None
    t_lap, v_lap = load_tunnel(student)
    t_gt, v_gt = load_tunnel(vdas)
    t_vid, th_vid, fr_vid = load_video(rec_dir)
    t_pi, v_pi = load_sent(t_lap.min() - 60, t_lap.max() + 60)
    if len(t_pi) == 0:
        sys.exit("no sent readings found in data/stream_logs or logs/stream for this time range")

    d, err = clock_offset(t_lap, v_lap, t_pi, v_pi)
    print(f"clock offset (tunnel PC - Pi, incl. serial delay): {d * 1000:+.0f} ms   mismatch after alignment {err:.4f} m/s")

    # ground truth on the Pi clock, paired with the camera angle at that instant
    t_gt_pi = t_gt - d
    inside = (t_gt_pi >= t_vid.min()) & (t_gt_pi <= t_vid.max())
    ok = ~np.isnan(th_vid)
    th_at = np.interp(t_gt_pi, t_vid[ok], th_vid[ok])
    frame_at = np.interp(t_gt_pi, t_vid, fr_vid)
    print(f"ground-truth samples inside the video: {inside.sum()} of {len(t_gt)} "
          f"({(t_gt_pi[inside].max() - t_gt_pi[inside].min()) if inside.any() else 0:.1f} s)")

    # independent check: does ground-truth speed line up in time with the measured angle?
    m = inside & (v_gt > 0)
    if m.sum() > 20:
        grid = np.arange(t_gt_pi[m].min(), t_gt_pi[m].max(), 0.05)
        g = np.interp(grid, t_gt_pi[m], v_gt[m])
        lags = np.arange(-5.0, 5.0, 0.05)
        cc = []
        for L in lags:
            a = np.interp(grid + L, t_vid[ok], th_vid[ok])
            cc.append(np.corrcoef(g, a)[0, 1])
        best = lags[int(np.nanargmax(cc))]
        print(f"ground truth vs camera angle: correlation {np.nanmax(cc):.3f} at lag {best:+.2f} s "
              f"(lag ~0 = aligned; correlation at lag 0: {cc[int(np.argmin(np.abs(lags)))]:.3f})")

    if out:
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["gt_time_tunnel_epoch", "gt_time_pi_uk", "ground_truth_mps", "camera_theta_raw_deg",
                        "video_frame", "inside_video"])
            for i in range(len(t_gt)):
                w.writerow([f"{t_gt[i]:.6f}", datetime.fromtimestamp(t_gt_pi[i], ZoneInfo("Europe/London")).isoformat(timespec="milliseconds"),
                            f"{v_gt[i]:.4f}", f"{th_at[i]:.4f}", f"{frame_at[i]:.1f}", int(inside[i])])
        print("wrote", out)


if __name__ == "__main__":
    main()
