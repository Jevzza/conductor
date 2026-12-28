"""Data made on Windows used on another computer (conductor/pathmap.py): the same song keys, files found through the map."""
import hashlib
import json
import os
import posixpath
import types

import pytest

from conductor import analysis, library, pathmap, playlists
from conductor.nn import rounds


@pytest.fixture
def mapped():
    yield pathmap.use
    pathmap.use({})


def _posix(monkeypatch):
    """pathmap as it runs on Linux (its own os only)."""
    monkeypatch.setattr(pathmap, "os", types.SimpleNamespace(path=posixpath, name="posix", sep="/", pathsep=":"))
    monkeypatch.setattr(pathmap, "HERE", "/srv/tree")
    monkeypatch.setattr(posixpath, "abspath", posixpath.normpath)


def test_no_map_changes_nothing(tmp_path, mapped):
    mapped({})
    f = tmp_path / "a.mp3"
    f.write_bytes(b"x" * 10)
    st = {"parent0": {"path": "D:\\n.pt"}}
    assert pathmap.local("D:\\Music\\a.mp3") == "D:\\Music\\a.mp3" and pathmap.local(None) is None
    assert pathmap.orig(str(f)) == os.path.abspath(str(f)) and pathmap.each_path(st, pathmap.orig) is st and pathmap.env("D:\\a;E:\\b") == "D:\\a;E:\\b"
    raw = f"{os.path.abspath(str(f))}|10|{int(os.stat(f).st_mtime)}|{analysis.ANALYSIS_VERSION}"
    assert analysis.cache_key(str(f)) == hashlib.sha1(raw.encode()).hexdigest()[:16]


def test_a_map_file_is_never_read_on_windows(tmp_path, monkeypatch):
    (tmp_path / "m.json").write_text(json.dumps({"D:\\Music": "/srv/music"}))
    monkeypatch.setattr(pathmap, "FILE", str(tmp_path / "m.json"))
    monkeypatch.setattr(pathmap, "_MAP", None)
    assert bool(pathmap._map()) == (os.name != "nt")


def test_linux_paths_both_ways(monkeypatch, mapped):
    _posix(monkeypatch)
    mapped({"H:\\c_dev": ".", "H:\\c": ".", "D:\\Music": "/srv/music", "D:\\Music\\Own": "/data/own/"})
    L, O = pathmap.local, pathmap.orig
    assert L("D:\\Music\\Set II\\Ä - b.mp3") == "/srv/music/Set II/Ä - b.mp3"
    assert L("d:/music/x.mp3") == "/srv/music/x.mp3" and L("D:\\Music\\") == "/srv/music"
    assert L("D:\\Music\\Own\\x.mp3") == "/data/own/x.mp3"                     # the longest match
    assert L("D:\\Musical\\x.mp3") == "D:\\Musical\\x.mp3" and L("/srv/music/x.mp3") == "/srv/music/x.mp3"
    assert L("H:\\c\\cache\\s.wav") == L("H:\\c_dev\\cache\\s.wav") == "/srv/tree/cache/s.wav"
    assert O("/srv/music/Set II/Ä - b.mp3") == "D:\\Music\\Set II\\Ä - b.mp3"
    assert O("/srv/tree/cache/s.wav") == "H:\\c_dev\\cache\\s.wav"             # two folders here in one: the first names it
    assert O("D:\\Music\\x.mp3") == "D:\\Music\\x.mp3" and O("/elsewhere/x") == "/elsewhere/x"
    assert pathmap.env("H:\\c\\g1;D:\\Music\\g2") == "/srv/tree/g1:/srv/music/g2" and pathmap.env("1") == "1"
    st = {"parent0": {"path": "H:\\c_dev\\models\\n.pt"}, "rounds": [{"net": {"path": "H:\\c_dev\\r1\\n.pt"}, "flags": {"A": "1"}}], "best": None}
    here = pathmap.each_path(st, L)
    assert here["rounds"][0]["net"]["path"] == "/srv/tree/r1/n.pt" and pathmap.each_path(here, O) == st


def test_same_key_through_the_map(tmp_path, mapped, monkeypatch):
    """A song under a mapped folder has the key its Windows path gives; its analysis is found and keeps the Windows path."""
    music = tmp_path / "music" / "Set"
    music.mkdir(parents=True)
    f = music / "a.mp3"
    f.write_bytes(b"x" * 7)
    os.utime(f, (1700000000.7, 1700000000.7))
    mapped({"Q:\\Songs": str(tmp_path / "music")})
    key = hashlib.sha1(f"Q:\\Songs\\Set\\a.mp3|7|1700000000|{analysis.ANALYSIS_VERSION}".encode()).hexdigest()[:16]
    assert analysis.cache_key(str(f)) == analysis.cache_key("Q:\\Songs\\Set\\a.mp3") == key
    monkeypatch.setattr(playlists, "_load", lambda: {"playlists": {"Set": "Q:\\Songs\\Set"}})
    folder = playlists.all_playlists()["Set"]
    assert library.scan(folder) == [str(f)]
    (tmp_path / (key + ".json")).write_text(json.dumps({"path": "Q:\\Songs\\Set\\a.mp3", "ml": 1, "curve": {}}))
    assert analysis.load_or_analyze(library.scan(folder)[0], str(tmp_path), backfill=False, cached_only=True)["path"] == "Q:\\Songs\\Set\\a.mp3"


def test_registering_a_playlist_keeps_the_config_text(mapped, monkeypatch):
    mapped({"Q:\\Songs": "elsewhere"})
    saved = {}
    monkeypatch.setattr(playlists, "_load", lambda: {"playlists": {"Set": "Q:\\Songs\\Set"}})
    monkeypatch.setattr(playlists, "_save", saved.update)
    playlists.register("New", "R:\\New")
    assert saved["playlists"] == {"Set": "Q:\\Songs\\Set", "New": "R:\\New"}


def test_the_game_on_linux(monkeypatch):
    """Only a command line that starts with a Windows path and names the game's exe."""
    import re
    seen = []
    monkeypatch.setattr(rounds, "os", types.SimpleNamespace(name="posix"))
    monkeypatch.setattr(rounds.subprocess, "run", lambda cmd, **k: seen.append(cmd) or types.SimpleNamespace(returncode=1))
    assert rounds.game_running() is False
    pat = re.compile(seen[0][-1].replace("[\\]", r"[\\]"), re.I)          # (POSIX: a backslash is itself inside brackets)
    assert pat.search("S:\\common\\Game\\binaries\\Darktide.exe --x")
    for other in ("/srv/darktide/.venv/bin/python -m conductor.nn.rounds run", "python -m conductor.net_director rollout x_darktide_1.jsonl",
                  "/usr/bin/wrapper S:\\Game\\binaries\\Darktide.exe", "bash -c pgrep -f Darktide.exe"):
        assert not pat.search(other)
