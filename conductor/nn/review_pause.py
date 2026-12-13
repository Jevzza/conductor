"""Holds training still while the watch page is playing (2026-12-12 user: train while I review, but the review must work).

    python -m conductor.nn.review_pause <text in the training command line>     runs until killed
Suspends every process whose command line has that text while review/live/status.json says "running", resumes it after.
A page closed without "stop" can't hold training for ever: a run counts for MAX_S at most."""
from __future__ import annotations

import json
import os
import sys
import time

from .seam import HERE

STATUS = os.path.join(HERE, "review", "live", "status.json")
MAX_S = 35 * 60.0


def reviewing() -> bool:
    try:
        st = json.load(open(STATUS, encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if st.get("state") == "starting":
        return time.time() - st.get("updated", 0) < 90
    return st.get("state") == "running" and time.time() - st.get("start_wall", 0) < MAX_S


def main(text: str):
    import psutil
    held, me = False, os.getpid()
    while True:
        want = reviewing()
        n = 0
        for p in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                cl = " ".join(p.info["cmdline"] or [])
                if p.info["pid"] == me or text not in cl or "review_pause" in cl or "python" not in (p.info["name"] or "").lower():
                    continue
                stopped = p.status() == psutil.STATUS_STOPPED
                if want and not stopped:
                    p.suspend(); n += 1
                elif held and not want:
                    p.resume(); n += 1
            except (psutil.Error, OSError):
                pass
        if want != held:
            print(time.strftime("%H:%M:%S"), "review playing: training held" if want else "review stopped: training goes on", n, flush=True)
            held = want
        time.sleep(1.0)


if __name__ == "__main__":
    main(sys.argv[1])
