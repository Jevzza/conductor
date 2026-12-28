"""Data made on Windows, used on another computer (2026-12-22, training on a Linux PC).

Song keys are made from the Windows path of the song file, and the caches hold Windows paths ("path" of an analysed song,
"file" of a cut call-out, the nets of a self-training pass). On another computer cache/path_map.json (git-ignored, only on that
computer) says where those folders are:

    {"H:\\\\conductor": ".", "D:\\\\Music": "~/conductor_data/music"}        (as the JSON file spells it)

Left: a Windows folder; everything under it is covered, the longest match counts. Right: the folder here, with the same
files, names and file times; a relative one starts at the tree (the folder of config.json), "." is the tree itself. Two
Windows folders may point at one folder here: the first in the file is then the one its songs are named by.

local(p) = where the file is here; orig(p) = the Windows text a key is made from (and what is stored). A Track's path stays
the Windows text everywhere: levels, recent songs and keys agree on both computers; only opening a file asks local().
No map file, or Windows: local(p) is p, orig(p) is os.path.abspath(p), nothing changes.

    python -m conductor.pathmap         is the copied data whole here: folders, song keys, file times, files that training
                                        would do without silently; exit code 0 = yes
"""
from __future__ import annotations

import json
import os
import re

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILE = os.path.join(HERE, "cache", "path_map.json")
_WIN = re.compile(r"^[A-Za-z]:[\\/]")
_MAP: list | None = None          # [(Windows folder, local folder)] in the file's order; None: not read yet


def use(pairs: dict) -> None:
    """The map from now on ({} = none)."""
    global _MAP
    _MAP = [(w.replace("/", "\\").rstrip("\\"), os.path.normpath(os.path.join(HERE, os.path.expanduser(d)))) for w, d in pairs.items()]


def _map() -> list:
    if _MAP is None:
        pairs = {}
        if os.name != "nt" and os.path.exists(FILE):      # (never on Windows: a copied-back cache must not change its keys)
            with open(FILE, encoding="utf-8") as fh:       # a broken file is an error: without the map every key is wrong
                pairs = json.load(fh)
        use(pairs)
    return _MAP


def _under(p: str, folder: str, sep: str) -> str | None:
    """The rest of p below folder ("" = the folder itself), None: not in it."""
    if p == folder:
        return ""
    return p[len(folder) + 1:] if p.startswith(folder + sep) else None


def local(p):
    """Where this file or folder is on this computer. Anything the map does not cover comes back as it is."""
    m = _map()
    if not m or not isinstance(p, str) or not _WIN.match(p):
        return p
    w, best = p.replace("/", "\\").rstrip("\\"), None
    for win, here in m:
        r = _under(w.lower(), win.lower(), "\\")          # (Windows does not tell H: from h:)
        if r is not None and (best is None or len(win) > len(best[0])):
            best = (win, here)
    if best is None:
        return p
    rest = w[len(best[0]) + 1:]
    return os.path.join(best[1], *rest.split("\\")) if rest else best[1]


def orig(p: str) -> str:
    """The Windows text of a path, as the computer that made the data spells it."""
    m = _map()
    if not m:
        return os.path.abspath(p)
    if _WIN.match(p) and os.name != "nt":
        return p.replace("/", "\\")
    a, best = os.path.abspath(p), None
    for win, here in m:
        r = _under(a, here, os.sep)
        if r is not None and (best is None or len(here) > len(best[1])):
            best = (win, here, r)
    if best is None:
        return a
    return best[0] + ("\\" + best[2].replace(os.sep, "\\") if best[2] else "")


def each_path(o, f):
    """o (JSON data) with f put over every "path" in it; o itself when there is no map."""
    if not _map():
        return o
    if isinstance(o, dict):
        return {k: f(v) if k == "path" and isinstance(v, str) else each_path(v, f) for k, v in o.items()}
    return [each_path(v, f) for v in o] if isinstance(o, list) else o


def env(v: str) -> str:
    """A switch's value for a process started here: Windows folders, split by ";", as the folders here."""
    if not _map() or not _WIN.match(v):
        return v
    return os.pathsep.join(local(x) for x in v.split(";"))


# read with "if it exists": a copy without one of these trains (or splits train / held-out) differently and says nothing
QUIET = ("cache/nn/holdout.json", "cache/nn/song_events.pkl", "cache/nn/song_energy.pkl", "cache/nn/song_struct.pkl",
         "cache/nn/song_profiles.pt", "cache/nn/level_maps.pt", "cache/nn/ears_cal.pt", "cache/nn/mert_lib.pt", "cache/levels.json",
         "cache/roles/songmap_sections.json", "cache/roles/labels.json", "review/ab/answers.json", "review/hooks/picks.json",
         "models/seamnet_ft.pt")


def _recording_times() -> list:
    """Recordings whose size or file time is not the one the replay caches were made with (they would be replayed again by
    today's code, and other rows trained on). (The sizes and times in mission_end.py's cache.)"""
    p = os.path.join(HERE, "cache", "nn", "mission_ends.json")
    if not os.path.exists(p):
        return ["(no cache/nn/mission_ends.json to compare with)"]
    with open(p, encoding="utf-8") as fh:
        c = json.load(fh)
    out = []
    for n, r in c.items():
        f = os.path.join(HERE, "recordings", n)
        if isinstance(r, dict) and r.get("stamp") and (not os.path.exists(f) or [os.path.getsize(f), os.path.getmtime(f)] != r["stamp"]):
            out.append(n)
    return out


def check() -> int:
    from .analysis import cache_key
    from .library import scan
    from .playlists import CACHE, all_playlists, train_folders
    print(f"{FILE}: " + (f"{len(_map())} folders" if _map() else "not used (no file, or Windows)"))
    for win, here in _map():
        print(f"  {win} -> {here}" + ("" if os.path.isdir(here) else "   MISSING HERE"))
    bad = 0
    lists = all_playlists()
    for name, folder in [*lists.items(), *((f, f) for f in train_folders() if f not in lists.values())]:
        files = scan(folder) if os.path.isdir(folder) else []
        ok = sum(os.path.exists(os.path.join(CACHE, cache_key(p) + ".json")) for p in files)
        bad += ok < len(files) or not files
        print(f"  {'ok ' if files and ok == len(files) else 'BAD'} {name}: {ok} of {len(files)} songs have their analysis under their key")
    if bad:
        print("  songs without an analysis: a wrong folder, or a file time that was not kept in the copy")
    gone, times = [f for f in QUIET if not os.path.exists(os.path.join(HERE, *f.split("/")))], _recording_times()
    print(f"  {'BAD' if gone else 'ok '} files training would do without silently: {', '.join(gone) or 'all here'}")
    print(f"  {'BAD' if times else 'ok '} recordings with another size or time than their caches: {', '.join(times) or 'none'}")
    return 1 if bad or gone or times else 0


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(check())
