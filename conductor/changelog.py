"""The music-change log. The app logs every music change it makes (what -> what, where, how, the game state) to
cache/live/changes.jsonl. The marking page (mark_data.py) reads it as the timing-label source.

A change forced by a downvote (a song left at once) carries "forced": "downvote", so the marks and reward tools can
leave it out.
"""
from __future__ import annotations

import json
import os
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE = os.path.join(HERE, "cache", "live")
CHANGES = os.path.join(LIVE, "changes.jsonl")
STYLE = {"punch": "punch", "seam": "cut", "plain": "cut", "blend": "xfade1"}   # hand-made moves -> route styles


def _append(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def record(cue, prev_track, prev_pos, game_t, state, prev_state=None) -> None:
    if cue.action not in ("play",) or cue.track is None:
        return
    r = cue.route or {}
    t_out = cue.at if cue.at is not None else (prev_pos or 0.0) + (cue.delay or 0.0)
    steps = r.get("steps") or [{"b": cue.track.title, "t_in": float(cue.start), "bars": None,
                                "style": r.get("style") or STYLE.get(cue.style, "punch")}]
    row = {"wall": time.time(), "game_t": game_t, "state": state, "reason": cue.reason,
           "a": prev_track.title if prev_track else None, "a_pos": prev_pos, "t_out": float(t_out),
           "b": cue.track.title, "t_in": float(steps[0]["t_in"]), "steps": steps,
           "style": r.get("style") or cue.style, "planned": bool(r), "plan": r.get("plan"), "score": r.get("score"), "by": r.get("by"),
           "heard_wall": time.time() + max(0.0, cue.delay or 0.0), "prev_state": prev_state}
    if getattr(cue, "forced", None):
        row["forced"] = cue.forced
    try:                                  # 2026-11-23: up / down / same
        from .song_roles import direction
        row["dir"] = direction(prev_state, state)
    except Exception:
        row["dir"] = None
    _append(CHANGES, row)
