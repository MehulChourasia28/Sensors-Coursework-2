#!/usr/bin/env python3
"""Error of the live sensor output against the tunnel reference, from the logged runs.

usage: python3 tools/evaluate_runs.py [run folder ...]      (default: every calibrated run)

Reads aligned.csv in each folder. Only samples with a reference speed of 2-10 m/s are scored.
Runs 1 and 2 were recorded before calibration, so they are left out unless named.
"""
import csv
import math
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "data" / "runs"
DEFAULT = ("run3_20261216", "final1_20261217", "final2_20261217")
BAND = (2.0, 10.0)


def errors(path):
    """Sensor minus reference (m/s) for every sample in the band."""
    with open(path, newline="") as f:
        pairs = [(float(r["ground_truth_mps"]), float(r["student_mps"])) for r in csv.DictReader(f)
                 if r["ground_truth_mps"] and r["student_mps"]]
    return [v - ref for ref, v in pairs if BAND[0] <= ref <= BAND[1]]


def main():
    folders = [Path(a) for a in sys.argv[1:]] or [RUNS / name for name in DEFAULT]
    print(f"{'run':<18}{'samples':>8}{'MSE':>8}{'RMSE':>8}{'bias':>8}   (m/s, reference {BAND[0]:g}-{BAND[1]:g} m/s)")
    for folder in folders:
        e = errors(folder / "aligned.csv")
        if not e:
            print(f"{folder.name:<18}{0:>8}   no samples in the band")
            continue
        mse = sum(x * x for x in e) / len(e)
        print(f"{folder.name:<18}{len(e):>8}{mse:>8.3f}{math.sqrt(mse):>8.3f}{sum(e) / len(e):>+8.3f}")


if __name__ == "__main__":
    main()
