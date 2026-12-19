#!/bin/bash
# Demo: live feed + 200 Hz USB stream, nothing recorded or logged to disk.
#   scripts/demo.sh  -> opens the live feed window and a key-driven setup panel in this terminal:
#                  focus meter, auto colour teach, zero, USB status.   q quits and stops everything.
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"     # repository root (also works through a symlink)
cd "$ROOT" || exit 1

if systemctl is-active --quiet pendulum-tracker || pgrep -f "python3 -m windsensor\.app" >/dev/null; then
  echo "The tracker is already running (the camera can only be used once). Stop it first:"
  echo "  pkill -f 'windsensor.app'"
  exit 1
fi

python3 -m windsensor.app --stream-log none >>server.log 2>&1 &
APP=$!
stop() {
  kill -TERM "$APP" 2>/dev/null
  wait "$APP" 2>/dev/null
  echo "Stopped."
}
trap stop EXIT
trap 'exit 0' INT TERM

python3 scripts/demo_ctl.py "$APP"
