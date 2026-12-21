import json
import os
import types

from conductor.downvotes import Downvotes, migrate, song_id


def T(title, path=None):
    return types.SimpleNamespace(title=title, path=path or f"/m/{title}.mp3")


def mk(tmp_path, mirror=True):
    return Downvotes(str(tmp_path / "downvotes.json"), str(tmp_path / "mirror.txt") if mirror else None)


def test_add_twice_is_one_entry(tmp_path):
    d = mk(tmp_path)
    d.use("A")
    assert d.add("A", T("Song")) is True
    assert d.add("A", T("song")) is False          # case-folded, set not toggled
    assert d.count("A") == 1 and d.has(T("SONG"))


def test_remove_and_reload(tmp_path):
    d = mk(tmp_path)
    d.use("A")
    d.add("A", T("One")); d.add("A", T("Two"))
    sid = song_id("A", "One")
    e = d.remove(sid)
    assert e["title"] == "One" and e["playlist"] == "A"
    assert d.remove(sid) is None
    d2 = mk(tmp_path); d2.use("A")
    assert d2.has(T("Two")) and not d2.has(T("One"))   # survived a reload from disk


def test_per_playlist_independence(tmp_path):
    d = mk(tmp_path)
    d.add("A", T("X"))
    d.use("A"); assert d.has(T("X"))
    d.use("B"); assert not d.has(T("X"))
    d.add("B", T("X"))
    d.remove(song_id("A", "X"))
    assert d.has(T("X"))                                # B's stays
    assert d.has(T("X"), "B") and not d.has(T("X"), "A")


def test_mirror_format_and_stamp(tmp_path):
    d = mk(tmp_path)
    s0 = d.stamp()
    d.add("Dark|Side", T("a|b"))
    d.write_mirror()
    text = open(d.mirror, encoding="utf-8").read()
    assert text == f"{song_id('Dark|Side', 'a|b')}|Dark/Side|a/b\n"      # '|' in names becomes '/'
    assert d.stamp() != s0
    s1 = d.stamp()
    d.add("Dark|Side", T("a|b"))                                          # no change -> same stamp
    assert d.stamp() == s1


def test_left_after_refusal_count(tmp_path):
    d = mk(tmp_path)
    tracks = [T("a"), T("b"), T("c")]
    assert d.left_after("P", tracks[0], tracks) == 2
    d.add("P", tracks[1])
    assert d.left_after("P", tracks[0], tracks) == 1   # app refuses: fewer than 2 left


def test_migration_carries_known_bans_only(tmp_path):
    folder = tmp_path / "list"; folder.mkdir()
    other = tmp_path / "unregistered"; other.mkdir()
    ratings = {}
    for i in range(3):
        ratings[str(folder / f"ban{i}.mp3")] = {"title": f"ban{i}", "rating": -1}
    for i in range(3):
        ratings[str(other / f"gone{i}.mp3")] = {"title": f"gone{i}", "rating": -1}
    for i in range(3):
        ratings[str(folder / f"like{i}.mp3")] = {"title": f"like{i}", "rating": 1}
    cache = tmp_path / "cache"; cache.mkdir()
    (cache / "ratings.json").write_text(json.dumps(ratings), encoding="utf-8")
    d = mk(tmp_path)
    n = migrate(d, str(cache), {"List": str(folder)})
    assert n == 3 and d.count("List") == 3 and d.total() == 3
    assert not (cache / "ratings.json").exists() and (cache / "ratings.json.bak_downvotes").exists()
    assert os.path.exists(d.path)
    assert migrate(mk(tmp_path), str(cache), {"List": str(folder)}) == 0   # runs once
