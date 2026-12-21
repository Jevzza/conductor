"""What kind of place in a song is this: "hot" (chorus / peak / heavy), "bridge" (bridge, breakdown, build) or "calm".

2026-12-13 user: "usually you wouldn't want to go from a peak to a calm, you want to go from a peak to a bridge or a
breakdown ... keep in the peak but drop the drums ... and then we do the reverse". Used by reflex.py and net_director.py.
"""
from __future__ import annotations

import json
import os
import pickle
import threading

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKL = os.path.join(HERE, "cache", "nn", "song_events.pkl")
SMALL = os.path.join(HERE, "cache", "nn", "song_sections.json")
_MAP: dict = {}
_lock = threading.Lock()


def load() -> dict:
    """{song key: [(start, end, label)]} from the song event map (read once; kept small on disk). Not for the audio thread."""
    with _lock:
        if not _MAP and os.path.exists(PKL):
            try:
                if os.path.getmtime(SMALL) < os.path.getmtime(PKL):
                    raise OSError
                _MAP.update(json.load(open(SMALL, encoding="utf-8")))
            except (OSError, ValueError):
                d = pickle.load(open(PKL, "rb"))
                d = d.get("songs", d)
                _MAP.update({k: [(round(a, 2), round(b, 2), l) for a, b, l, _ in v["sections"]]
                             for k, v in d.items() if isinstance(v, dict) and "sections" in v})
                with open(SMALL + ".tmp", "w", encoding="utf-8") as f:
                    json.dump(_MAP, f)
                os.replace(SMALL + ".tmp", SMALL)
    return _MAP


def kind(track, t: float) -> str:
    from .analysis import cache_key
    from .song_roles import role_of
    return kind_of(cache_key(track.path), role_of(track.segment_at(t)) if track.segments else "explore", t)


def kind_of(key: str, role, t: float) -> str:
    """The same from a song key and its section's role (training: gpu_routes.role_at)."""
    label = next((l for a, b, l in _MAP.get(key, ()) if a <= t < b), None)
    if label in ("breakdown", "build") or role in ("bridge", "build"):
        return "bridge"
    if role in ("horde", "peak", "skirmish"):
        return "calm" if label in ("intro", "outro") else "hot"
    return "calm"
