"""Song-part roles and the music states they serve (moved out of states.py, 2026-12-20).

Used by the live net (the calm start, the net's state input), by the training tools that map the existing trainer
ratings (review/ab/answers.json) onto song parts, and by the StateDirector replay that rebuilds old missions.

States (from the game intent):  calm · build · fight · horde · boss
"""
from __future__ import annotations

import os

POOL = {   # Song Map roles that serve each state, best first
    "calm": ("explore", "bridge"),
    "build": ("build",),
    "fight": ("skirmish", "horde"),
    "horde": ("horde", "peak"),
    "boss": ("peak", "horde"),
}
RANK = {"calm": 0, "build": 1, "fight": 2, "horde": 3, "boss": 4}
ROLE_RANK = {"explore": 0, "bridge": 0, "build": 1, "skirmish": 2, "horde": 3, "peak": 4}
LOUD_BRIDGE = float(os.environ.get("CONDUCTOR_LOUD_BRIDGE", 0.45))      # 2026-11-20: bridges this loud were marked "wrong for calm" (Mona Lisa, VLST...)
# a generated blend recipe the ratings are keyed on (the fallback when two beats can't lock)
UNLOCKED = "gen4_113442111001h31t0"


def state_of(intent) -> str | None:
    if intent is None or not intent.dynamic:
        return None
    if intent.mode != "combat":
        return "calm"
    return {2: "horde", 3: "boss"}.get(intent.tier, "fight")


def role_of(seg) -> str | None:
    """The Song Map role of a section (or a best guess for unlabelled ones)."""
    if seg.skip:
        return None
    if seg.bridge:
        return "bridge"
    r = getattr(seg, "user_role", None)
    if r:
        return None if r == "skip" else r
    if seg.role == "build":
        return "build"
    if seg.role == "combat":
        return "peak" if seg.energy >= 0.85 else "horde" if seg.energy >= 0.7 else "skirmish"
    return "explore"


def serves(seg, st: str) -> bool:
    """Is this section the right kind of music for a state? Loud bridges don't count as calm."""
    r = role_of(seg)
    if r not in POOL[st]:
        return False
    if st in (getattr(seg, "wrong", None) or ()):     # you marked it "wrong music" for this state (2026-11-30)
        return False
    return not (st == "calm" and r == "bridge" and seg.energy >= LOUD_BRIDGE)


def direction(prev, st) -> str | None:
    """'up' / 'down' / 'same' for a state change (names any case), None if unknown."""
    a, b = RANK.get(str(prev).lower()), RANK.get(str(st).lower())
    if a is None or b is None:
        return None
    return "up" if b > a else "down" if b < a else "same"
