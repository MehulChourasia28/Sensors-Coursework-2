# Vision-based wind-speed sensor

A 3D-printed pendulum hangs in a wind tunnel and swings as the wind pushes it. A Raspberry Pi camera outside the
tunnel tracks two orange markers on it, converts the swing angle to wind speed, and streams the speed and its
uncertainty over serial at 200 Hz.

Built for COMP0219 (sensors coursework) at University College London, 2026/27.

| At rest | Deflected by the wind |
|---|---|
| ![Sensor at rest in the wind tunnel, with both markers tracked](docs/images/sensor_at_rest.jpg) | ![Pendulum swung out by the wind, with both markers tracked](docs/images/sensor_deflected.jpg) |

*The right-hand image was taken before calibration, so the speed shown on it is not a real reading.*

## Results

Live output compared with the tunnel's own reference, for reference speeds of 2–10 m/s:

| Run | RMSE (m/s) | Bias (m/s) |
|---|---|---|
| Final run 1, 17 Dec 2026 | 0.28 | −0.11 |
| Final run 2, 17 Dec 2026 | 0.54 | −0.49 |

Neither run was used to fit the calibration. To reproduce the table, with no extra packages needed:

```bash
python3 tools/evaluate_runs.py
```

The plot shows run 3 before and after recalibration. Run 3 was one of the two runs used for the new fit, so its
0.18 m/s RMSE is not an independent test.

![Run 3 against the tunnel reference with the old and new calibrations](docs/images/run3_calibration.png)

## How it works

1. **Track.** Each frame is corrected for haze and tint, then the markers are found by colour. Once locked, the
   lower marker is only searched for at its known distance from the pivot.
2. **Correct the angle.** If the camera is not square to the swing, the angle looks squashed. The arm's length is
   fixed, so the software measures this effect from the video and removes it.
3. **Remove the swing.** The pendulum's motion is used to estimate the angle it would settle at.
4. **Convert to speed.** A curve fitted to wind tunnel data maps that angle to speed.
5. **Stream.** A Kalman filter fills in between camera frames to give 200 readings a second.

## Hardware

- Raspberry Pi 5 with a Raspberry Pi HQ Camera (Sony IMX477)
- 3D-printed stand, arm and 60 mm drag plate
- One 626 ball bearing as the pivot, with an M6 screw and nut
- Two orange markers: one at the pivot, one on the arm
- Serial link from `/dev/ttyAMA0` to the logging laptop

## Set-up

On the Raspberry Pi, from the repository root:

```bash
sudo apt install python3-picamera2
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
cp config/calibrated.json config.json
```

`config.json` holds the live settings and is updated as the sensor runs. Without it, speeds are only a rough
estimate.

## Running

| Command | What it does |
|---|---|
| `scripts/demo.sh` | Tracking and serial stream, with a set-up panel in the terminal. Nothing is recorded |
| `scripts/windtunnel.sh my_run` | The same stream, plus video, reading logs and a health log |
| `python3 -m windsensor.app --help` | Runs the tracker on its own and lists every option |

The dashboard is at `http://<pi-ip>:8000`. It has no password and is open to the whole network by default. When
running `windsensor.app` directly, add `--host 127.0.0.1` to keep it on the Pi.

Before each run:

1. Focus the lens using the focus score.
2. Check that both markers are circled. If not, press `a` in the demo panel to find them again.
3. With the wind off and the pendulum still, press `z` to zero. Do this again whenever the camera or sensor moves.

### Serial format

115200 baud, 200 lines a second, in m/s:

```
speed,uncertainty
5.213,0.281
```

The uncertainty is one standard deviation. If the markers are lost, the last speed is repeated and its uncertainty
grows. Nothing is sent until the markers are first found.

## Calibrating

Record a run with `scripts/windtunnel.sh`, log the tunnel reference at the same time, then fit one or more runs:

```bash
python3 tools/calibrate_ground_truth.py calibration.json student.csv vdas.csv recordings/<run>
```

Copy the result into `gt_fit` in `config.json`. The published data is not enough to repeat our own fit, because
that needs the original recordings (about 3 GB).

## Repository layout

```
windsensor/   Tracker, speed model, serial stream, recorder and dashboard
scripts/      Commands for running the sensor on the Pi
tools/        Alignment, calibration and evaluation
config/       Final calibrated settings
data/         Wind tunnel runs, stream logs and calibrations (see data/README.md)
deploy/       Optional systemd services
docs/         Images
```

## Credits

- **Mehul Chourasia:** mechanical design, 3D printing, and the vision and calibration software
- **Alex Brown:** final assembly and calibration

The software was developed with the help of Claude Code.
