"""Terminal controller for `demo` (demo.sh starts the app; this drives the setup steps by single keys).

Opens the live feed in a browser window, auto-teaches the marker colour if the saved one does not
lock, and shows the four things that matter during setup: focus, lock, zero, USB.
Keys:  a auto-teach   z zero   r re-acquire   f reset focus peak   q quit (stops everything)
"""
import json
import os
import select
import shutil
import subprocess
import sys
import termios
import time
import tty
import urllib.request

URL = "http://localhost:8000"
APP_PID = int(sys.argv[1]) if len(sys.argv) > 1 else None


def get(path, timeout=1.0):
    return json.load(urllib.request.urlopen(URL + path, timeout=timeout))


def post(path, body=None, timeout=8.0):
    req = urllib.request.Request(URL + path, data=json.dumps(body or {}).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        return True, json.load(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as e:
        try:
            return False, json.load(e).get("error", str(e))
        except Exception:
            return False, str(e)
    except Exception as e:
        return False, str(e)


def latest():
    """One tracker update from the server-sent event stream."""
    with urllib.request.urlopen(URL + "/api/events", timeout=1.5) as r:
        for line in r:
            if line.startswith(b"data:"):
                return json.loads(line[5:])
    return {}


def app_alive():
    if APP_PID is None:
        return True
    try:
        os.kill(APP_PID, 0)
        return True
    except OSError:
        return False


def open_browser():
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return "no desktop here - open " + URL + " in a browser"
    exe = shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("firefox")
    if not exe:
        return "no browser found - open " + URL
    args = [exe, "--app=" + URL, "--no-first-run", "--disable-session-crashed-bubble", "--window-size=1150,950"] \
        if "chromium" in exe else [exe, URL]
    subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    return "live feed window opened (" + URL + ")"


B, G, Y, R, D, X = "\033[1m", "\033[32m", "\033[33m", "\033[31m", "\033[2m", "\033[0m"


def main():
    print(f"{B}Pendulum demo{X} - starting camera...", flush=True)
    t0 = time.time()
    while True:
        try:
            get("/api/status")
            break
        except Exception:
            if not app_alive() or time.time() - t0 > 40:
                print(f"{R}The tracker did not start. Last lines of server.log:{X}")
                os.system("tail -15 server.log")
                return 1
            time.sleep(0.5)
    msg = open_browser()
    focus_best, zeroed, auto_tried, last_note = 0.0, None, False, msg
    t_up, t_frames = time.time(), None
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    print("\033[?25l", end="")                     # hide cursor
    drawn = 0
    try:
        while app_alive():
            try:
                st, ev = get("/api/status"), latest()
            except Exception:
                time.sleep(0.3)
                continue
            locked = bool(ev.get("locked")) and ev.get("ok")
            fps = float(st["camera"].get("fps") or 0)
            if fps > 0 and t_frames is None:
                t_frames = time.time()
            if fps == 0 and time.time() - t_up > 6:
                last_note = (f"{R}camera is not delivering frames - power off, reseat the camera ribbon cable "
                             f"(both ends, contacts the right way round), power on, run demo again{X}")
            # automatic first attempt: the saved colour did not lock within a few seconds of frames arriving
            if not auto_tried and not locked and t_frames is not None and time.time() - t_frames > 4:
                auto_tried = True
                ok, r = post("/api/detector", {"action": "autoteach"})
                last_note = (f"{G}auto-teach: markers found, colour learned{X}" if ok
                             else f"{Y}auto-teach: {r}{X}")
            if locked:
                auto_tried = True
            focus = float(st.get("focus") or 0)
            focus_best = max(focus_best, focus)
            s = st.get("serial") or {}
            frac = focus / focus_best if focus_best else 0
            bar = "#" * int(20 * frac) + "." * (20 - int(20 * frac))
            fcol = G if frac > 0.95 else (Y if frac > 0.8 else R)
            if locked:
                lock = f"{G}LOCKED{X} conf {ev.get('conf') or 0:.2f}  top {tuple(round(v) for v in ev['top'])}  tab {tuple(round(v) for v in ev['bot'])}"
            else:
                lock = f"{R}searching{X} ({ev.get('blobs', 0)} candidates)  -> press a (auto-teach) or click Teach colour in the window"
            if zeroed is None:
                zline = f"{Y}not zeroed this session{X} -> wind off, pendulum still, press z"
            else:
                zline = f"{G}zeroed{X} at {zeroed:.3f} deg"
            usb = (f"{G}{s.get('rate_hz', 0):.0f} Hz{X} last '{s.get('last')}'" if s.get("lines_sent")
                   else f"{Y}waiting for lock{X} (sends nothing until the markers lock)")
            if not s.get("open"):
                usb = f"{R}port not open: {s.get('error')}{X}"
            spd = ev.get("speed")
            lines = [
                f"{B}1 FOCUS{X}  {fcol}{bar}{X} {focus:7.0f}  (best {focus_best:.0f})   turn lens to the max, f = reset best",
                f"{B}2 LOCK {X}  {lock}",
                f"{B}3 ZERO {X}  {zline}",
                f"{B}4 USB  {X}  {usb}",
                f"         speed {spd if spd is None else f'{spd:.2f}'} m/s   angle {ev.get('mean', float('nan')):+.2f} deg   "
                f"camera {st['camera']['fps']:.0f} fps",
                f"{D}{last_note}{X}",
                f"{B}keys:{X} a auto-teach   z zero   r re-acquire   f reset focus best   q quit",
            ]
            if drawn:
                print(f"\033[{drawn}F", end="")
            for ln in lines:
                print("\033[2K" + ln)
            drawn = len(lines)
            sys.stdout.flush()

            if select.select([sys.stdin], [], [], 0.25)[0]:
                k = sys.stdin.read(1).lower()
                if k == "q":
                    break
                if k == "f":
                    focus_best, last_note = 0.0, "focus best reset"
                elif k == "a":
                    last_note = "auto-teach: looking for the markers..."
                    ok, r = post("/api/detector", {"action": "autoteach"})
                    last_note = (f"{G}auto-teach: markers found, colour learned - check the circles{X}" if ok
                                 else f"{Y}auto-teach: {r}{X}")
                elif k == "r":
                    ok, r = post("/api/detector", {"action": "reacquire"})
                    last_note = "re-acquiring (forgot the rig position)" if ok else f"{Y}{r}{X}"
                elif k == "z":
                    if not locked:
                        last_note = f"{Y}cannot zero: markers not locked{X}"
                    elif (ev.get("std") or 0) > 0.3:
                        last_note = f"{Y}pendulum still moving (sd {ev.get('std'):.2f} deg) - wait for it to settle, then z{X}"
                    else:
                        ok, r = post("/api/zero")
                        if ok:
                            zeroed, last_note = r["zero_deg"], f"{G}zeroed - speeds now read from this rest angle{X}"
                        else:
                            last_note = f"{Y}zero failed: {r}{X}"
        else:
            print(f"\n{R}The tracker stopped unexpectedly - see server.log{X}")
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        print("\033[?25h", end="", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
