"""One-line live status for windtunnel.sh (reads the app's /api/status)."""
import json
import sys
import urllib.request

try:
    d = json.load(urllib.request.urlopen("http://localhost:8000/api/status", timeout=1))
except Exception:
    print("\r  starting...                                                        ", end="", flush=True)
    sys.exit()
s, r, c = d.get("serial") or {}, d.get("recording") or {}, d["camera"]
usb = s.get("last") or "waiting for the pendulum (nothing sent until markers lock)"
if s.get("holding"):
    usb += " (held: markers lost)"
if not s.get("open"):
    usb += f" [port not open: {s.get('error')}]"
rec = f"REC {r.get('mb', 0):.0f} MB, {r.get('dropped', 0)} dropped" if r.get("active") else f"REC off ({r.get('reason')})"
print(f"\r  USB {usb} | {s.get('rate_hz', 0):.0f} Hz | camera {c['fps']:.0f} fps | {rec} | {r.get('free_gb')} GB free   ",
      end="", flush=True)
