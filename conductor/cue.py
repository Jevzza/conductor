"""A Cue: one change the player makes (what to play, from where, when, and how to join it).

The Conductor net's moves become Cues (net_director.py); the player (players.py) plays them; the offline rebuild
(reconstruct.py) and the training replays read them back from the action logs.
"""
from __future__ import annotations

from dataclasses import dataclass

from .library import Track


@dataclass
class Cue:
    track: Track
    start: float          # seconds into the track (for action="loop": the loop start)
    fade: float           # crossfade duration
    delay: float          # wait this long (to hit a bar line) before starting
    reason: str
    action: str = "play"  # play | loop (hold the current section with a seamless loop, no restart)
    loop: tuple[float, float] | None = None   # loop region for action="loop"
    at: float | None = None   # switch exactly when the current song reaches this position (a beat)
    curve: str = "power"      # crossfade shape: "linear" for near-identical audio (jump points)
    style: str = "punch"      # seam | blend | punch | plain (see LocalPlayer)
    fade_in: float | None = None   # seconds the destination fades in BEFORE the beat (None: player default)
    ring: bool = False        # the old part has a hit right on the switch: let it ring out instead of ducking it
    layer: float | None = None   # action="layer": drums+bass level (1 = full song, lower = lull)
    bridge: tuple | None = None  # (call-out file, seconds): played so that it ENDS on the switch beat
    sync: tuple[float, float] | None = None   # catch-up: (old song time, new song time) that coincide; start now, in phase
    route: dict | None = None    # learned join: {style, dur, fallback} built by routes._join

    def describe(self) -> str:
        if self.action == "loop":
            a, b = self.loop
            return f"{self.reason:<14} ⟲ {self.track.title} looping {a:.1f}-{b:.1f}s ({b - a:.1f}s)"
        seg = self.track.segment_at(self.start)
        join = f" join={self.route['style']}" if self.route else ""
        return (f"{self.reason:<14} → {self.track.title} @ {self.start:.0f}s "
                f"[{seg.role}/{seg.label} e={seg.energy:.2f}] fade={self.fade:.1f}s delay={self.delay:.2f}s{join}")
