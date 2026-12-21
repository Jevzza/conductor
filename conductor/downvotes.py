"""Downvoted songs: per playlist, never played again until the player brings them back.

The only song feedback left. A downvote only EXCLUDES a song from one playlist; it is never training data.

Store (next to config.json):  downvotes.json
    {"version": 1, "playlists": {"<playlist>": [{"id": "a1b2c3d4", "title": "...", "path": "...", "when": 1766100000}]}}
A song is matched by (playlist, title), case-folded; the path is kept for reference. The file on disk is never deleted.

Mirror for the game mod: %TEMP%\\conductor_downvotes.txt, one "id|playlist|title" line per song (UTF-8, written to a
temp file and renamed). The stamp (CRC32 of that text) goes on status line 2 as "dv <stamp>" so the mod notices changes.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import zlib

MIN_LEFT = 2            # a downvote is refused when fewer than this many other songs would remain
DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "downvotes.json")
MIRROR_PATH = os.path.join(os.environ.get("TEMP", "/tmp"), "conductor_downvotes.txt")


def _fold(s) -> str:
    return str(s or "").casefold()


def song_id(playlist: str, title: str) -> str:
    return hashlib.sha1((str(playlist) + "\0" + str(title)).encode("utf-8")).hexdigest()[:8]


def _clean(s) -> str:
    return str(s or "").replace("|", "/").replace("\r", " ").replace("\n", " ")


class Downvotes:
    def __init__(self, path: str, mirror: str | None = MIRROR_PATH):
        self.path = path
        self.mirror = mirror
        self.playlist: str | None = None
        self._data: dict[str, list[dict]] = {}
        self.version = 0                      # bumps on every change (caches keyed on it go stale)
        self._load()

    # ---- storage -------------------------------------------------------------------------------------------
    def _load(self) -> None:
        try:
            with open(self.path, encoding="utf-8") as f:
                raw = json.load(f).get("playlists", {})
            self._data = {str(k): [e for e in v if isinstance(e, dict) and e.get("title")]
                          for k, v in raw.items() if isinstance(v, list)}
        except (OSError, ValueError, AttributeError):
            self._data = {}

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "playlists": self._data}, f, indent=1, ensure_ascii=False)
        os.replace(tmp, self.path)

    # ---- queries -------------------------------------------------------------------------------------------
    def use(self, playlist: str | None) -> None:
        self.playlist = playlist
        self.version += 1

    def _find(self, playlist, title):
        t = _fold(title)
        for e in self._data.get(playlist or "", []):
            if _fold(e.get("title")) == t:
                return e
        return None

    def has(self, track, playlist: str | None = None) -> bool:
        """Is this track downvoted in the playlist in use (or the one given)?"""
        title = getattr(track, "title", track)
        return self._find(playlist or self.playlist, title) is not None

    def titles(self, playlist: str | None = None) -> set[str]:
        return {_fold(e["title"]) for e in self._data.get(playlist or self.playlist or "", [])}

    def count(self, playlist: str | None = None) -> int:
        return len(self._data.get(playlist or self.playlist or "", []))

    def total(self) -> int:
        return sum(len(v) for v in self._data.values())

    def rows(self) -> list[tuple[str, str, str]]:
        """(id, playlist, title) in a stable order: playlist, then title."""
        out = []
        for pl in sorted(self._data, key=str.casefold):
            for e in sorted(self._data[pl], key=lambda e: _fold(e["title"])):
                out.append((e.get("id") or song_id(pl, e["title"]), pl, e["title"]))
        return out

    def left_after(self, playlist: str, track, tracks) -> int:
        """How many songs of `tracks` would still be playable if `track` were downvoted in `playlist`."""
        gone = self.titles(playlist) | {_fold(getattr(track, "title", track))}
        return sum(1 for t in tracks if _fold(t.title) not in gone)

    # ---- changes -------------------------------------------------------------------------------------------
    def add(self, playlist: str, track) -> bool:
        """Set a downvote (never toggles). True if it is new, False if it was already there."""
        title = getattr(track, "title", str(track))
        if self._find(playlist, title) is not None:
            return False
        self._data.setdefault(playlist, []).append(
            {"id": song_id(playlist, title), "title": title, "path": getattr(track, "path", ""), "when": int(time.time())})
        self.version += 1
        self.save()
        return True

    def remove(self, sid: str) -> dict | None:
        for pl, items in self._data.items():
            for e in items:
                if (e.get("id") or song_id(pl, e["title"])) == sid:
                    items.remove(e)
                    if not items:
                        del self._data[pl]
                    self.version += 1
                    self.save()
                    return dict(e, playlist=pl)
        return None

    def remove_matching(self, text: str) -> list[dict]:
        hits = [r for r in self.rows() if _fold(text) in _fold(r[2])]
        return [x for x in (self.remove(r[0]) for r in hits) if x]

    # ---- the mod's mirror ----------------------------------------------------------------------------------
    def mirror_text(self) -> str:
        return "".join(f"{i}|{_clean(pl)}|{_clean(t)}\n" for i, pl, t in self.rows())

    def stamp(self) -> int:
        return zlib.crc32(self.mirror_text().encode("utf-8")) & 0xFFFFFFFF

    def write_mirror(self) -> None:
        if not self.mirror:
            return
        try:
            tmp = self.mirror + ".tmp"
            with open(tmp, "w", encoding="utf-8", newline="\n") as f:
                f.write(self.mirror_text())
            os.replace(tmp, self.mirror)
        except OSError:
            pass


def _folder_of(path: str) -> str:
    return os.path.normcase(os.path.abspath(os.path.dirname(path)))


def migrate(store: Downvotes, cache_dir: str, playlists: dict) -> int:
    """Once, when downvotes.json does not exist yet: carry old bans (cache/ratings.json) whose folder is a registered
    playlist over as downvotes; drop likes and bans on unknown folders; rename the old file to *.bak_downvotes.
    `playlists` maps name -> folder. Returns the number carried."""
    old = os.path.join(cache_dir, "ratings.json")
    if os.path.exists(store.path) or not os.path.exists(old):
        return 0
    try:
        with open(old, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return 0
    folders = {os.path.normcase(os.path.abspath(p)): n for n, p in playlists.items()}
    n = 0
    for path, v in data.items():
        if not isinstance(v, dict) or v.get("rating") != -1:
            continue
        name = folders.get(_folder_of(path))
        if name is None:
            fo = _folder_of(path)
            name = next((nm for f_, nm in folders.items() if fo.startswith(f_ + os.sep)), None)
        if name and store.add(name, type("T", (), {"title": v.get("title") or os.path.basename(path), "path": path})()):
            n += 1
    if not os.path.exists(store.path):
        store.save()
    try:
        os.replace(old, old + ".bak_downvotes")
    except OSError:
        pass
    return n
