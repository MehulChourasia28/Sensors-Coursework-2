# Data

## `runs/`

Each folder is one wind tunnel run.

| Folder | Tunnel reference | Sensor calibration at the time |
|---|---|---|
| `run1_20261211` | GIGA pitot (noisy) | None: streamed speeds are placeholders, so use the angles |
| `run2_20261211` | VDAS | None: streamed speeds are placeholders, so use the angles |
| `run3_20261216` | VDAS | Run 2 only (`calibration_run2.json`) |
| `final1_20261217` | VDAS | Runs 2 and 3 (`calibration_joint.json`) |
| `final2_20261217` | VDAS | Runs 2 and 3 (`calibration_joint.json`) |

| File | Contents |
|---|---|
| `vdas.csv` | Reference air speed from the tunnel (the GIGA sensor for run 1) |
| `student.csv` | Every reading the logging laptop received from this sensor. "Student" is the logging software's name for the sensor under test |
| `aligned.csv` | Reference and sensor speed paired in time by the logging software |
| `camera_angle.csv` | Reference speed paired with the raw camera angle (runs 1 to 3), from `tools/align_ground_truth.py` |

The VDAS reference reads pressure in whole pascals, so it is coarse at low speed: about 0.4 m/s per step at 2 m/s.

## `stream_logs/`

Every line the Raspberry Pi sent during runs 1 to 3, stamped with the Pi's clock. `tools/align_ground_truth.py`
compares these with `student.csv` to find the offset between the two clocks.

## `calibration/`

Fitted angle-to-speed models, written by `tools/calibrate_ground_truth.py`. `calibration_joint.json` is the final
one, and is already included in `config/calibrated.json`. Paths inside these files refer to the original
recordings, which are not published because of their size (about 3 GB).
