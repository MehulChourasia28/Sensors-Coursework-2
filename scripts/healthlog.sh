#!/bin/bash
# Logs Pi health every 2 s to health.log (synced to disk, so the last lines survive a crash).
# Usage: scripts/healthlog.sh &        Read after a crash: tail -30 health.log
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
while true; do
  t=$(date '+%F %T')
  temp=$(vcgencmd measure_temp | cut -d= -f2)
  thr=$(vcgencmd get_throttled | cut -d= -f2)
  v=$(vcgencmd pmic_read_adc EXT5V_V | sed 's/.*=//')
  mem=$(free -m | awk '/Mem:/{print $7"MB avail"} /Swap:/{print "swap "$3"MB"}' | tr '\n' ' ')
  load=$(cut -d' ' -f1-3 /proc/loadavg)
  pid=$(pgrep -f "windsensor\.app" | head -1)
  rss=$(ps -o rss= -p "$pid" 2>/dev/null | awk '{print int($1/1024)"MB"}')
  fps=$(curl -s -m 1 localhost:8000/api/status | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['camera']['fps'])" 2>/dev/null)
  echo "$t temp=$temp throttled=$thr 5V=$v $mem load=$load app_rss=${rss:-down} fps=${fps:-?}" >> health.log
  sync health.log
  sleep 2
done
