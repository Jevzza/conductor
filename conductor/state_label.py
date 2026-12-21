"""The music-state label the Conductor net reads as an input (decisions._game, columns 5-9: "director" state).

Until 2026-12-20 this label came from the StateDirector that ran under the net (states.py _tick). That director is
gone from the live path; this is its state machine without the music. It picks nothing: it is told what the music does
(a move cued: `busy`; a move landed in a part: `land`) and labels the game's state (song_roles.state_of) with the same
waits the training labels have:
  - a move cued and not yet landed: no change (busy);
  - after a move lands, its part gets a dwell (StateDirector._commit): 3 s / two bars; a bridge or build up to 4.5 s,
    or up to 20 s when it is calm; a build-up into a drop: until the drop; a layered blend: until it has landed.
    Only a boss, a fight starting out of calm (once the blend is heard) and horde after the first two bars break it;
  - the hysteresis: a fight starting or a boss at once; up within the fight after UP_HOLD s; out of the fight after
    CALM_WAIT s of calm; down between fight levels after DOWN_WAIT s, once the level has held DOWN_HOLD s.
"""
from __future__ import annotations

import os

from .song_roles import RANK, state_of

UP_HOLD = float(os.environ.get("CONDUCTOR_UP_HOLD", 15.0))       # s in a state before a step up (not boss/fight start)
DOWN_WAIT = float(os.environ.get("CONDUCTOR_DOWN_WAIT", 8.0))    # s the lower state must hold before stepping down
DOWN_HOLD = float(os.environ.get("CONDUCTOR_DOWN_HOLD", 20.0))   # s in a state before a step down between fight intensities
CALM_WAIT = float(os.environ.get("CONDUCTOR_CALM_WAIT", 3.0))    # s of calm before leaving fight music


def dwell(role: str | None, state: str | None, start: float, part_end: float, period: float,
          lead_drop: float | None = None) -> float:
    """How long a part that was just moved into holds the label (StateDirector._commit)."""
    two_bars = 8 * period
    if lead_drop is not None:
        return (lead_drop - start) + min(3.0, two_bars)
    if role in ("bridge", "build") and state == "calm":
        return max(two_bars, min(20.0, part_end - start))
    if role in ("bridge", "build"):
        return max(two_bars, min(4.5, part_end - start))
    return min(3.0, two_bars)


class StateLabel:
    def __init__(self):
        self.state: str | None = None
        self.since = 0.0
        self._cand: tuple[str, float] | None = None
        self._busy_until = 0.0
        self._hold_until = self._hold_strong_until = 0.0
        self._blend_from = -1e9

    # ── what the music does (the labeller is told; it decides nothing) ──
    def busy(self, until: float) -> None:
        """A move is cued: the label waits until it has landed."""
        self._busy_until = max(self._busy_until, until)

    def land(self, now: float, role: str | None, start: float, part_end: float, period: float,
             lead_drop: float | None = None, layered_until: float | None = None) -> None:
        """A move landed at `now` in a part (role, its start in the song, where it ends, the beat period)."""
        two_bars = 8 * period
        d = dwell(role, self.state, start, part_end, period, lead_drop)
        self._hold_until = now + d
        self._hold_strong_until = now + min(d, two_bars)
        if lead_drop is not None:
            self._hold_strong_until = self._hold_until
        if layered_until is not None and layered_until > now:
            self._hold_until = max(self._hold_until, layered_until)
            self._hold_strong_until = max(self._hold_strong_until, layered_until)
            self._blend_from = now

    # ── the label ──
    def update(self, intent, now: float, playing: bool = True) -> str | None:
        """The label at `now`. `intent` may be a profile Intent or a state name already. playing=False: None."""
        st = intent if intent is None or isinstance(intent, str) else state_of(intent)
        if st is None or not playing:
            self.state, self._cand = None, None
            return None
        if now < self._busy_until:
            return self.state
        breaks = self.state == "calm" and st in ("fight", "horde") and now >= self._blend_from + 1.0
        if now < self._hold_until and st != "boss" and not breaks:
            if not (st == "horde" and now >= self._hold_strong_until):
                return self.state
        if self.state is None:
            self.state, self.since, self._cand = st, now, None
        elif st != self.state:
            if self._cand is None or self._cand[0] != st:
                self._cand = (st, now)
            up = RANK[st] > RANK[self.state]
            if st == "boss" or (up and self.state == "calm"):
                wait, hold = 0.0, 0.0
            elif up:
                wait, hold = 0.0, UP_HOLD
            elif st == "calm":
                wait, hold = CALM_WAIT, 0.0
            else:
                wait, hold = DOWN_WAIT, DOWN_HOLD
            if now - self._cand[1] >= wait and now - self.since >= hold:
                self.state, self.since, self._cand = st, now, None
        else:
            self._cand = None
        return self.state
