import types

from conductor import app
from conductor.downvotes import Downvotes, song_id


def T(title):
    return types.SimpleNamespace(title=title, path=f"/m/{title}.mp3")


class Player:
    def __init__(self, t): self.t = t
    def now_playing(self): return self.t


class Director:
    def __init__(self, tracks, cur):
        self.lib = types.SimpleNamespace(tracks=tracks); self.track = cur
        self.skips = 0; self.leaves = 0
    def skip(self): self.skips += 1
    def leave(self): self.leaves += 1


def ev(**kw):
    return types.SimpleNamespace(data=kw)


def setup(tmp_path, n=4):
    tr = [T(f"s{i}") for i in range(n)]
    dv = Downvotes(str(tmp_path / "d.json"), str(tmp_path / "m.txt")); dv.use("P")
    return tr, dv, Director(tr, tr[0]), Player(tr[0])


def test_downvote_says_leaves_once_and_excludes(tmp_path):
    tr, dv, d, p = setup(tmp_path)
    app._handle_user(ev(action="downvote"), p, d, dv, "P")
    assert dv.has(tr[0], "P") and d.leaves == 1 and d.skips == 0
    assert app._feedback["text"] == '"s0" has been downvoted and will no longer be played.'
    assert open(dv.mirror, encoding="utf-8").read().startswith(song_id("P", "s0"))


def test_downvote_twice_and_refusal(tmp_path):
    tr, dv, d, p = setup(tmp_path, n=3)
    app._handle_user(ev(action="downvote"), p, d, dv, "P")        # 2 others remain: allowed
    p.t = tr[1]
    app._handle_user(ev(action="downvote"), p, d, dv, "P")        # 1 would remain: refused
    assert not dv.has(tr[1], "P")
    assert "fewer than 2 songs left" in app._feedback["text"]
    p.t = tr[0]
    app._handle_user(ev(action="downvote"), p, d, dv, "P")
    assert app._feedback["text"] == '"s0" is already downvoted.'


def test_old_rating_events_do_nothing(tmp_path):
    tr, dv, d, p = setup(tmp_path)
    before = dv.total()
    for a in ("rate", "rate_change", "rate_timing"):
        app._handle_user(ev(action=a, value=-1), p, d, dv, "P")
    assert dv.total() == before and d.leaves == 0 and d.skips == 0


def test_undownvote_known_and_unknown(tmp_path):
    tr, dv, d, p = setup(tmp_path)
    app._handle_user(ev(action="downvote"), p, d, dv, "P")
    app._handle_user(ev(action="undownvote", id=song_id("P", "s0")), p, d, dv, "P")
    assert not dv.has(tr[0], "P") and app._feedback["text"] == '"s0" is back in P.'
    app._handle_user(ev(action="undownvote", id="deadbeef"), p, d, dv, "P")
    assert "isn't on the downvoted list" in app._feedback["text"]


def test_nothing_playing(tmp_path):
    tr, dv, d, p = setup(tmp_path)
    d.track = None; p.t = None
    app._handle_user(ev(action="downvote"), p, d, dv, "P")
    assert "nothing to downvote" in app._feedback["text"]


def test_status_line_two(tmp_path, monkeypatch):
    tr, dv, d, p = setup(tmp_path)
    monkeypatch.setattr(app, "STATUS_PATH", str(tmp_path / "status.txt"))
    app._write_status(tr[0], dv)
    lines = open(tmp_path / "status.txt", encoding="utf-8").read().split("\n")
    assert lines[0] == "s0" and lines[1] == f"dv {dv.stamp()}"
