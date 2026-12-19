"""Debug: sample all Python thread stacks for a while and write a summary (enabled by SAMPLE_S=<seconds>)."""
import collections, sys, threading, time, traceback


def start(seconds, path="sampler.txt", interval=0.002):
    def run():
        time.sleep(5)                                  # let the camera settle first
        counts, me, n = collections.Counter(), threading.get_ident(), 0
        names = {}
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            names.update({t.ident: t.name for t in threading.enumerate()})
            for tid, fr in sys._current_frames().items():
                if tid == me:
                    continue
                st = traceback.extract_stack(fr)[-3:]
                key = (names.get(tid, tid), " <- ".join(f"{f.name}:{f.lineno}" for f in reversed(st)))
                counts[key] += 1
            n += 1
            time.sleep(interval)
        with open(path, "w") as f:
            f.write(f"{n} samples\n")
            for (name, where), c in counts.most_common(40):
                f.write(f"{100 * c / n:5.1f}%  [{name}]  {where}\n")
    threading.Thread(target=run, daemon=True, name="sampler").start()
