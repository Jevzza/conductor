"""Small helpers the training, render and song-prep tools share (moved out of the old tuner, tune.py, 2026-12-20)."""
from __future__ import annotations

import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAYLISTS = ("Darktide", "Darktide II", "Video Games")      # the playlists the recorded missions are replayed with


def _low_priority():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    try:
        import psutil
        import threadpoolctl
        threadpoolctl.threadpool_limits(2)
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass


def _game_running() -> bool:
    try:
        import psutil
        return any((p.info["name"] or "").lower() == "darktide.exe" for p in psutil.process_iter(["name"]))
    except Exception:
        return False


def _libs():
    """{playlist: (Library, {title: Track})} of the training playlists that are registered here."""
    from .library import Library
    from .playlists import all_playlists
    pls = all_playlists()
    out = {}
    for name in PLAYLISTS:
        if name in pls:
            lib = Library.build(pls[name], os.path.join(HERE, "cache"), progress=lambda m: None, backfill=False, cached_only=True)
            out[name] = (lib, {t.title: t for t in lib.tracks})
    return out


def training_library():
    """Every registered playlist's songs, once each (2026-11-23: answers and in-game ratings on songs outside
    Darktide II used to be dropped from training)."""
    from .library import Library
    from .playlists import all_playlists
    folders = [__import__("conductor.playlists", fromlist=["train_music"]).train_music()] + [f for f in all_playlists().values() if os.path.isdir(f)]
    tracks, seen = [], set()
    for f in dict.fromkeys(folders):
        for t in Library.build(f, os.path.join(HERE, "cache"), progress=lambda m: None,
                               backfill=False, cached_only=True).tracks:
            if t.title not in seen:
                seen.add(t.title); tracks.append(t)
    return Library(tracks)
