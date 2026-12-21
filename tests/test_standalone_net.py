"""Standalone (tabletop) mode played by the net only (2026-12-20): a button sets the net's game input, the net picks, the
part it lands on loops until the next press. No StateDirector anywhere; no net = standalone stays off."""
import os
import types

import pytest

from conductor import standalone_net as SN

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Player:
    def __init__(self):
        self.loops, self.playing = [], None

    def set_loop(self, loop, xfade=0.25):
        self.loops.append(loop)

    def now_playing(self):
        return self.playing


@pytest.fixture
def d(monkeypatch):
    monkeypatch.setattr(SN.TableDirector, "_prepare", lambda self: None)
    return SN.TableDirector(types.SimpleNamespace(tracks=[]), ratings=None, player=Player())


@pytest.fixture
def parts(monkeypatch):
    from conductor.nn import gpu_routes as GR
    monkeypatch.setattr(GR, "struct", lambda: {"k": {"sec": [(0.0, 10.0, "explore", 0.2), (10.0, 20.0, "horde", 0.8)]}})


def test_no_state_director_in_standalone():
    for f in ("standalone_net.py", "standalone.py"):
        src = open(os.path.join(HERE, "conductor", f), encoding="utf-8").read()
        assert "StateDirector" not in src and "from .states" not in src and "from . import states" not in src, f


def test_director_has_no_inner(d):
    assert "inner" not in d.__dict__
    assert d.engine == "net"
    with pytest.raises(AttributeError):
        d.legacy                                     # no fallback reads through to an old director


def test_press_sets_the_game_input_and_asks_the_net(d):
    d._looped = ("k", 0.0, 10.0)
    d._press("fight", 100.0)
    assert d.gs.state == "fight" and d.state == "fight"
    assert d._want["st"] == "fight" and d._want["up"]
    assert d.player.loops[-1] is None and d._looped is None      # the loop is let go: the net answers the press


def test_same_button_again_asks_nothing(d):
    d._press("calm", 100.0)
    assert d._want is None


def test_no_press_no_move(d, monkeypatch):
    monkeypatch.setattr(d, "_load", lambda: (_ for _ in ()).throw(AssertionError("net asked without a press")))
    assert d._want is None
    assert d._decide(5.0, 3.0) is None
    assert d._decide(5.0, 3.0, stems_only=True) is None          # no stem rides of its own either


def test_landed_part_loops_until_the_next_press(d, parts):
    d.rows = [{"key": "k", "t": 0.0}]
    d._busy_until = 0.0
    d._hold(50.0, 12.0)
    assert d.player.loops == [(10.0, 20.0)]
    d._hold(51.0, 15.0)                                          # looping it already
    assert d.player.loops == [(10.0, 20.0)]
    d._press("boss", 52.0)
    assert d.player.loops[-1] is None


def test_no_loop_while_the_blend_runs(d, parts):
    d.rows = [{"key": "k", "t": 0.0}]
    d._busy_until = 60.0
    d._hold(50.0, 12.0)
    assert d.player.loops == []


def test_nothing_found_drops_the_press(d):
    d._want = {"st": "fight", "up": True, "tries": SN.TRIES, "last": -1e9}
    assert d._hurry(10.0) is True


def test_skip(d):
    d.skip()
    assert d._calm_next == "next song"                           # nothing for the net yet: the calm start
    d.net_active = True
    d.skip()
    assert d._want.get("skip")


def test_give_up_restarts_the_net(d):
    d.give_up()
    assert d.down and d._down_until > 0


def test_make_off_without_the_net(monkeypatch):
    import conductor.app as app
    from conductor import playlists
    monkeypatch.setattr(playlists, "_load", lambda: {})
    monkeypatch.setattr(app, "net_on", lambda cfg: "no graphics card")
    assert SN.make(None, None, None) is None
    assert SN.WHY == "no graphics card"


def test_session_stays_off_without_the_net(monkeypatch):
    from conductor import library, standalone
    monkeypatch.setattr(library.Library, "build", staticmethod(lambda *a, **k: types.SimpleNamespace(tracks=[1])))
    monkeypatch.setattr(SN, "make", lambda *a: None)
    monkeypatch.setattr(SN, "WHY", "no graphics card", raising=False)
    s = object.__new__(standalone.Session)
    s.ready, s.lists, s.director, s.ratings, s.player, s.cache = {"p": (1, 1)}, {"p": "x"}, None, None, None, ""
    s.msg = ""
    assert s._open("p") is False
    assert s.director is None
    assert s.msg.startswith("Standalone mode needs the Conductor net") and "no graphics card" in s.msg
