"""2026-12-21 pass 25 (docs/goals.md "Staying at the same intensity"): the numbers and tests that the move list, the
teachers and goal_check must share. No heavy imports: the game reads this too.

The user's rule: keep playing while the part fits. Loop only when the song's own next part leaves the intensity the crowd
needs, land before it starts, over 1-2 bars at most. Real changes of intensity and song changes keep their long blends.

  CONDUCTOR_SHORT_LOOPS=1  moves + two net inputs (live: in the switch file): in-song moves that stay at the same intensity
                           are 1-2 bars; four loop moves leave on the last bar lines before the song's next part
  CONDUCTOR_HUB_MOVES=1    moves (live): in the hub only calm songs and explore / bridge landings are offered
  CONDUCTOR_FB_LOOP=1      teachers only: the points of nn/feedback.py that follow the rule above
All off by default: without them nothing here is used.

THE WINDOW. The net decides about every EVERY_S s, and not at all while a blend runs. A built blend needs LEAD_S s before
its switch (96 % of the player's builds: conductor_net.BLEND_LEAD). window() is the time in which the first decision always
has a loop in reach: the lead, one missed decision, up to one bar until the next bar line, and a 1-bar blend. So a loop
decided at any first look into the window lands in time; later looks may only have the straight join left (no build).
The move itself then waits for the LAST bar line that still lands in time, so what is heard is at most EARLY_BARS bars early."""
from __future__ import annotations

import os

ON = os.environ.get("CONDUCTOR_SHORT_LOOPS", "0") == "1"
HUB_MOVES = os.environ.get("CONDUCTOR_HUB_MOVES", "0") == "1"
TEACH = os.environ.get("CONDUCTOR_FB_LOOP", "0") == "1"

LEAD_S = 2.5              # s a built blend needs before its switch
STRAIGHT_LEAD_S = 0.6     # ... a straight join (as the song's jump points)
EVERY_S = 2.0             # s between two live decisions
MAX_BARS = 2.0            # a join that stays at the same intensity is never longer
EARLY_BARS = 2.0          # landing more bars than this before the misfit part: too early (the same loop is needed again)
LAND_TOL = 0.3            # s: section lines and bar lines come from two trackers
LEFT_S = 32.0             # the "fits on for" input's full scale
UP_ROLES = ("skirmish", "horde", "peak")
CALM_ROLES = ("explore", "bridge")
SHORT = ("gen1_", "gen2_")   # the short layered blends' style names (routes.SHORT_PLANS)


def window(bar):
    """s before a misfit part from which a loop is the right answer (bar: s, a number or an array)."""
    return LEAD_S + EVERY_S + 2.0 * bar


def early(bar):
    return EARLY_BARS * bar + LAND_TOL


def is_short(style: str) -> bool:
    return str(style).startswith(SHORT)


def hot(role) -> bool:
    return role in UP_ROLES


def bar_of(st) -> float:
    import numpy as np
    db = st["db"] if st is not None else ()
    return float(np.median(np.diff(np.asarray(db, np.float64)))) if len(db) > 8 else 2.0


def _other(role, up_now: bool, hub: bool) -> bool:
    """A part of the other kind: calm against intense; in the hub anything that isn't explore / bridge."""
    if role == "skip":
        return False
    return role not in CALM_ROLES if hub else hot(role) != up_now


def next_other(st, p: float, up_now: bool, hub: bool = False):
    """(song time, role) of the song's next part of the other kind after p, or None."""
    for s0, _, role, _ in st["sec"]:
        if s0 > p + 0.05 and _other(role, up_now, hub):
            return float(s0), role
    return None


def lasts(st, t: float, hub: bool = False) -> float:
    """Song seconds from t on at t's own intensity: to the next part of the other kind, or the song's end."""
    from .gpu_routes import role_at
    n = next_other(st, t, hot(role_at(st, t)), hub)
    return max(0.0, (float(st["len"]) if n is None else n[0]) - t)


def to_calm(st, t: float):
    """Song seconds until the song's own next explore / bridge part, 0 when one plays, None when there is none."""
    from .gpu_routes import role_at
    if role_at(st, t) in CALM_ROLES:
        return 0.0
    return next((float(s0) - t for s0, _, role, _ in st["sec"] if s0 > t + 0.05 and role in CALM_ROLES), None)


def run_start(st, p: float):
    """Song time where the stretch of parts at p's intensity began."""
    from .gpu_routes import role_at
    up, start = hot(role_at(st, p)), None
    for s0, s1, role, _ in reversed([s for s in st["sec"] if s[0] <= p + 0.05]):
        if role == "skip" or hot(role) != up:
            break
        start = float(s0)
    return start
