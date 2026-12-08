"""In-game decision feed (2026-12-05). User: no telemetry graph - just show when transitions happen, when it
decides to remix, and when it picks a moment. v3: a kill-feed-style list of the conductor's decisions.

The app writes %TEMP%/conductor_viz.txt; the mod's HudElementConductorViz reads it.
  v 3
  t <unix>                       wall clock (the mod hides a stale feed)
  e <age s> <kind> <text>        one decision, newest last; kind picks the colour:
                                 song part layered remix back rest boss stinger
"""
from __future__ import annotations

import collections
import os
import time

PATH = os.path.join(os.environ.get("TEMP", "/tmp"), "conductor_viz.txt")
KEEP_S = 20.0
WRITE_S = 0.25


class Viz:
    def __init__(self):
        self.events = collections.deque()
        self._last_write = -1e9

    def event(self, kind: str, text: str) -> None:
        now = time.monotonic()
        self.events.append((now, kind, " ".join(str(text).split())[:70]))
        while len(self.events) > 12 or (self.events and self.events[0][0] < now - KEEP_S):
            self.events.popleft()

    def write(self) -> None:
        now = time.monotonic()
        if now - self._last_write < WRITE_S:
            return
        self._last_write = now
        while self.events and self.events[0][0] < now - KEEP_S:
            self.events.popleft()
        lines = ["v 3", f"t {time.time():.1f}"] + [f"e {now - t:.2f} {k} {x}" for t, k, x in self.events]
        try:
            tmp = PATH + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            os.replace(tmp, PATH)
        except OSError:
            pass


def kind_of(text: str) -> str:
    """Colour class for a feed line (feed.Feed.say texts)."""
    t = text.lower()
    if t.startswith("song:"):
        return "song"
    if "stinger" in t:
        return "stinger"
    if "drums & bass down" in t:
        return "remix"
    if "drums & bass back" in t:
        return "back"
    if "boss" in t:
        return "boss"
    if "layered" in t or "ai blend" in t:
        return "layered"
    return "part"
