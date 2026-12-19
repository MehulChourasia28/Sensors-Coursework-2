"""Live video recording for offline work.

Clean (un-annotated) camera frames are written to
    recordings/<session>/partNNN.mjpeg   concatenated JPEGs (plays in VLC / ffplay)
    recordings/<session>/partNNN.csv     one row per frame:
        frame,uk_time,t_mono,offset,bytes,detected,theta_raw_deg,top_x,top_y,bot_x,bot_y
uk_time is the capture time in Europe/London (same clock as the serial stream log), so frames
can be matched to streamed readings. offset/bytes locate each JPEG in the .mjpeg for random
access (see read_frames below). A new part starts every segment_s, so a crash loses at most one
part. Recording stops by itself when free disk space falls below min_free_gb.

JPEG encoders hold Python's GIL, so encoding inside the app would stall the tracker. Encoding
therefore runs in a separate process: the camera thread copies each frame into a shared-memory
ring slot (~0.5 ms) and sends a small message; if no slot is free the frame is dropped (counted),
the tracker is never blocked.

Convert a part to a normal video:  ffmpeg -framerate 60 -i part000.mjpeg -c copy part000.mkv
"""
import csv
import multiprocessing as mp
import queue
import shutil
import threading
import time
from datetime import datetime
from multiprocessing import shared_memory
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

UK = ZoneInfo("Europe/London")
SLOTS = 16          # ~0.27 s of frames at 60 fps


def read_frames(part_csv):
    """Offline helper: yield (row dict, BGR frame) for every frame of a recorded part."""
    import cv2
    part_csv = Path(part_csv)
    with open(part_csv.with_suffix(".mjpeg"), "rb") as vid, open(part_csv) as f:
        for row in csv.DictReader(f):
            vid.seek(int(row["offset"]))
            buf = np.frombuffer(vid.read(int(row["bytes"])), np.uint8)
            yield row, cv2.imdecode(buf, cv2.IMREAD_COLOR)


# --------------------------------------------------------------------------- encoder process
def _encoder_main(inq, outq, quality, segment_s, min_free):
    import signal
    import simplejpeg
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl+C hits the whole group: let the app tell us to finish
    outq.put(("ready",))
    shm = ring = None
    vid = cfile = w = None
    session_dir, part, part_t, offset, frames, nbytes = None, -1, 0.0, 0, 0, 0
    last_disk, last_report = 0.0, 0.0

    def close_part():
        nonlocal vid, cfile, w
        for f in (vid, cfile):
            if f:
                f.close()
        vid = cfile = w = None

    def open_part():
        nonlocal vid, cfile, w, part, part_t, offset
        close_part()
        part += 1
        base = session_dir / f"part{part:03d}"
        vid = open(base.with_suffix(".mjpeg"), "wb")
        cfile = open(base.with_suffix(".csv"), "w", newline="")
        w = csv.writer(cfile)
        w.writerow(["frame", "uk_time", "t_mono", "offset", "bytes", "detected", "theta_raw_deg",
                    "top_x", "top_y", "bot_x", "bot_y"])
        part_t, offset = time.monotonic(), 0

    while True:
        msg = inq.get()
        kind = msg[0]
        if kind == "quit":
            close_part()
            break
        if kind == "shm":                       # ("shm", name, shape)
            if shm:
                shm.close()
            shm = shared_memory.SharedMemory(name=msg[1])
            ring = np.ndarray((SLOTS, *msg[2]), np.uint8, buffer=shm.buf)
        elif kind == "start":                   # ("start", session_dir)
            close_part()
            session_dir, part, frames, nbytes = Path(msg[1]), -1, 0, 0
        elif kind == "stop":
            close_part()
            session_dir = None
            outq.put(("stats", frames, nbytes, None))
        elif kind == "frame":                   # ("frame", slot, t_cap, t_wall, ok, raw, top, bot)
            _, slot, t_cap, t_wall, ok, raw, top, bot = msg
            now = time.monotonic()
            try:
                if session_dir is None:
                    continue
                if now - last_disk > 2.0:
                    last_disk = now
                    if shutil.disk_usage(session_dir).free < min_free:
                        close_part()
                        session_dir = None
                        outq.put(("stats", frames, nbytes, f"stopped: disk nearly full (<{min_free / 1e9:.0f} GB free)"))
                        continue
                if vid is None or now - part_t > segment_s:
                    open_part()
                jpg = simplejpeg.encode_jpeg(ring[slot], quality=quality, colorspace="BGR", colorsubsampling="420")
                vid.write(jpg)
                w.writerow([frames, datetime.fromtimestamp(t_wall, UK).isoformat(timespec="milliseconds"),
                            f"{t_cap:.6f}", offset, len(jpg), int(ok), "" if raw is None else f"{raw:.5f}",
                            *(top or ("", "")), *(bot or ("", ""))])
                offset += len(jpg)
                frames += 1
                nbytes += len(jpg)
                if frames % 60 == 0:
                    vid.flush()
                    cfile.flush()
            except Exception as e:              # disk error etc.: stop this recording, keep running
                close_part()
                session_dir = None
                outq.put(("stats", frames, nbytes, f"stopped: error {e}"))
            finally:
                outq.put(("free", slot))        # runs on `continue` too: the slot is always returned
            if now - last_report > 0.5:
                last_report = now
                outq.put(("stats", frames, nbytes, None))
    if shm:
        shm.close()


# --------------------------------------------------------------------------- app side
class Recorder:
    def __init__(self, folder, quality=85, segment_s=300, min_free_gb=3.0):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.min_free = min_free_gb * 1e9
        ctx = mp.get_context("spawn")           # never fork a process that owns the camera
        self.inq, self.outq = ctx.Queue(), ctx.Queue()
        self.proc = ctx.Process(target=_encoder_main, args=(self.inq, self.outq, quality, segment_s, self.min_free),
                                daemon=True, name="recorder")
        self.proc.start()
        self.lock = threading.Lock()
        self.ready = threading.Event()              # set once the encoder process has started up
        self.shm = self.ring = None
        self.free = queue.SimpleQueue()
        self.active = False
        self.session = None
        self.frames = self.bytes = self.dropped = 0
        self.started = None
        self.reason = None
        threading.Thread(target=self._listen, daemon=True, name="recorder-listen").start()

    def _listen(self):
        while True:
            msg = self.outq.get()
            if msg[0] == "ready":
                self.ready.set()
            elif msg[0] == "free":
                self.free.put(msg[1])
            elif msg[0] == "stats":
                self.frames, self.bytes = msg[1], msg[2]
                if msg[3]:                       # the encoder stopped by itself
                    with self.lock:
                        self.active, self.reason = False, msg[3]

    def start(self, name=None):
        if not self.ready.wait(20):                 # don't start before the encoder can take frames
            self.reason = "not started: encoder process did not start"
            return self.status()
        with self.lock:
            if self.active:
                return self.status()
            free = shutil.disk_usage(self.dir).free
            if free < self.min_free:
                self.reason = f"not started: only {free / 1e9:.1f} GB free"
                return self.status()
            stamp = datetime.now(UK).strftime("%Y%m%d_%H%M%S")
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (name or "")).strip("_")
            self.session = f"rec_{stamp}" + (f"_{safe}" if safe else "")
            (self.dir / self.session).mkdir(parents=True, exist_ok=True)
            self.inq.put(("start", str(self.dir / self.session)))
            self.frames = self.bytes = self.dropped = 0
            self.started, self.reason = time.time(), None
            self.active = True
        return self.status()

    def stop(self, reason="stopped"):
        with self.lock:
            if self.active:
                self.active, self.reason = False, reason
                self.inq.put(("stop",))
        return self.status()

    def submit(self, frame, t_cap, rec):
        """Camera thread: copy the frame into a free ring slot and hand it over. Never blocks."""
        if not self.active:
            return
        if self.ring is None or self.ring.shape[1:] != frame.shape:
            self._make_ring(frame.shape)
        try:
            slot = self.free.get_nowait()
        except queue.Empty:
            self.dropped += 1
            return
        np.copyto(self.ring[slot], frame)
        self.inq.put(("frame", slot, t_cap, time.time() - (time.monotonic() - t_cap), bool(rec.get("ok")),
                      rec.get("raw"), rec.get("top"), rec.get("bot")))

    def _make_ring(self, shape):
        if self.shm:
            self.shm.close()
            self.shm.unlink()
        self.shm = shared_memory.SharedMemory(create=True, size=SLOTS * int(np.prod(shape)))
        self.ring = np.ndarray((SLOTS, *shape), np.uint8, buffer=self.shm.buf)
        self.free = queue.SimpleQueue()
        for i in range(SLOTS):
            self.free.put(i)
        self.inq.put(("shm", self.shm.name, shape))

    def close(self):
        self.stop()
        self.inq.put(("quit",))
        self.proc.join(timeout=5)                   # encoder drains the queue, closes the files
        if self.shm:
            self.shm.close()
            self.shm.unlink()

    def status(self):
        dur = (time.time() - self.started) if (self.active and self.started) else None
        return {"active": self.active, "session": self.session, "frames": self.frames,
                "dropped": self.dropped, "mb": round(self.bytes / 1e6, 1),
                "seconds": None if dur is None else round(dur, 1),
                "fps": round(self.frames / dur, 1) if dur else None,
                "free_gb": round(shutil.disk_usage(self.dir).free / 1e9, 1),
                "reason": self.reason, "encoder_alive": self.proc.is_alive()}
