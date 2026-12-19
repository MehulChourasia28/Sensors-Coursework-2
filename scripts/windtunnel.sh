#!/bin/bash
# One command for a wind-tunnel session. Starts, until Ctrl+C:
#   * dashboard            http://<pi-ip>:8000
#   * 200 Hz stream to USB /dev/ttyAMA0, 115200 baud, lines "speed,uncertainty"
#   * reading log          logs/stream/stream_<date>_<hour>.csv  (UK time, every line sent)
#   * video recording      recordings/rec_<UK time>_<name>/partNNN.mjpeg + .csv (per-frame UK time)
#   * health log           health.log
# Usage:  scripts/windtunnel.sh [run-name]          e.g.  scripts/windtunnel.sh 10ms_test
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"     # repository root (also works through a symlink)
cd "$ROOT" || exit 1
NAME="${1:-run}"

if systemctl is-active --quiet pendulum-tracker || pgrep -f "python3 -m windsensor\.app" >/dev/null; then
  echo "The tracker is already running (the camera can only be used once). Stop it first:"
  echo "  sudo systemctl stop pendulum-tracker    or    pkill -f 'windsensor.app'"
  exit 1
fi

FREE=$(df --output=avail -BG "$ROOT" | tail -1 | tr -dc 0-9)
IP=$(hostname -I | awk '{print $1}')
echo "Wind tunnel session '$NAME'"
echo "  dashboard  : http://$IP:8000"
echo "  USB stream : /dev/ttyAMA0 @ 115200, 200 Hz, 'speed,uncertainty'"
echo "  readings   : $ROOT/logs/stream/"
echo "  video      : $ROOT/recordings/  (~13 GB/hour, ${FREE} GB free, stops itself below 3 GB)"
echo "  Ctrl+C to stop and save everything."
echo

scripts/healthlog.sh >/dev/null 2>&1 &
HEALTH=$!
python3 -m windsensor.app --record --record-name "$NAME" >>server.log 2>&1 &
APP=$!

stop() {
  echo; echo "Stopping (saving video and logs)..."
  kill -TERM "$APP" 2>/dev/null; wait "$APP" 2>/dev/null
  kill "$HEALTH" 2>/dev/null
  REC=$(ls -td recordings/rec_* 2>/dev/null | head -1)
  [ -n "$REC" ] && echo "Video   : $ROOT/$REC ($(du -sh "$REC" | cut -f1))"
  echo "Readings: $ROOT/logs/stream/$(ls -t logs/stream 2>/dev/null | head -1)"
  exit 0
}
trap stop INT TERM

sleep 6
while kill -0 "$APP" 2>/dev/null; do
  python3 scripts/status_line.py
  sleep 2
done
echo; echo "The tracker stopped unexpectedly. Last lines of server.log:"; tail -15 server.log
kill "$HEALTH" 2>/dev/null
exit 1
