"""2026-12-22: "answered already" by the scoreboard's rule (feedback.open_moment), the deadline, and the players' own lead times
in the move list (tiers.moves). No graphics card, no real songs."""
import os
_ENV = dict(os.environ)
os.environ.update(CUDA_VISIBLE_DEVICES="-1", CONDUCTOR_FB_ONE_ANSWER="1", CONDUCTOR_FB_HELD2="1", CONDUCTOR_TIERS="1", CONDUCTOR_FREE="1",
                  CONDUCTOR_STATE_IN="1", CONDUCTOR_LEAD_TIMES="1", CONDUCTOR_INSERT_OVER_BLEND="1")
import random
import numpy as np
import pytest
from conductor.nn import feedback as FB, gpu_routes as GR, tiers as TI
os.environ.clear()
os.environ.update(_ENV)                                   # the switches are read on import: the other tests keep theirs

BAR = 2.0


@pytest.fixture(autouse=True)
def song(monkeypatch):
    db = np.arange(0, 200, BAR)
    st = {"db": db, "beats": np.arange(0, 200, BAR / 4), "len": 200.0, "sec": [(0, 60, "bridge", .4), (60, 200, "horde", .9)], "hooks": [(100.0, 4.0)],
          "_fb": {"db": db, "bar": BAR, "big": True, "hot": True, "calm": True, "peak": False}}
    monkeypatch.setattr(GR, "struct", lambda: {"s": st})
    monkeypatch.setattr(TI, "pieces", lambda k: {"hit": (90.0, 1.0)})
    monkeypatch.setattr(TI, "stingers", lambda k: {})
    monkeypatch.setattr(TI, "_sung", lambda *a: False)
    monkeypatch.setattr(GR, "fight_landing", lambda *a, **k: 100.0)
    monkeypatch.setattr(GR, "landing", lambda *a, **k: 20.0)


@pytest.fixture(autouse=True)
def over_blend(monkeypatch):
    monkeypatch.setenv("CONDUCTOR_INSERT_OVER_BLEND", "1")     # (read live)


def mom(p, mo, **k):
    return dict({"key": "s", "pdec": p, "cur": {"key": "s", "t0": 0.0, "at": p - 10.0}, "pre": [], "mo": mo}, **k)


def test_open_and_due():
    held, due, bld = FB.open_moment(mom(50.5, [(0.3, "grabbed", "medium")]))
    assert not held and due == pytest.approx(1.5) and bld == due


def test_an_unrelated_or_late_hit_answers_nothing():
    m = mom(50.5, [(0.3, "grabbed", "medium")], since_accent=5.0, acc=[5.0])          # a hit 5 s ago with no moment then
    assert not FB.open_moment(m)[0]
    # a hit that came after its moment's bar line: the old rule lets the next moment go, the scoreboard does not
    m = mom(52.5, [(5.0, "elites", "medium"), (0.4, "elites", "medium")], since_accent=2.6, acc=[7.4], since_move=1e9)
    assert FB.held(m) and not FB.open_moment(m)[0]
    # the moment's bar line (50) was 2.5 s ago, the hit came 1.5 s ago: too late, and nothing is open
    m = mom(52.5, [(3.0, "grabbed", "medium")], since_accent=1.5, acc=[8.5])
    assert FB.open_moment(m)[:2] == (True, FB.NO_DUE)


def test_answered_in_time_lets_equal_go_but_not_bigger():
    acc = dict(since_accent=3.0, acc=[7.0])                   # heard ~47.8, the moment was at 47.3
    small = mom(50.5, [(3.2, "elites", "medium"), (0.3, "elites", "medium")], **acc)
    assert FB.open_moment(small)[0]
    more = mom(50.5, [(3.2, "elites", "medium"), (0.3, "grabbed", "medium")], **acc)      # same tier, higher priority
    assert FB.held(more) and not FB.open_moment(more)[0]
    major = mom(50.5, [(3.2, "elites", "medium"), (0.3, "boss", "major")], **acc)
    assert not FB.open_moment(major)[0]


def test_a_blend_still_to_be_heard_answers():
    m = mom(50.5, [(0.3, "grabbed", "medium")], runs=[("blend", 11.5, 15.0)], since_move=0.2)
    assert FB.open_moment(m)[0]
    m["runs"] = [("blend", 15.5, 19.0)]                       # a bar too late
    assert not FB.open_moment(m)[0]


def test_first_horde_has_four_seconds_for_a_build():
    _, due, bld = FB.open_moment(mom(50.0 + 1.5, [(0.7, "crowd", "major")]))
    assert due == pytest.approx(0.5) and bld == pytest.approx(3.3)


def rows(p, **k):
    out = {}
    for c in TI.moves(mom(p, [], **k), random.Random(1)):
        out[" ".join(c[0].split(" ")[:2]) if c[6] == "layer" and "big" not in c[0] else c[0].split(" ->")[0].split(" (none")[0]] = c
    return out


def test_moves_land_when_the_player_plays_them():
    r = rows(49.6)                                            # the bar line is 0.4 s away
    assert r["layer big hit"][4] == pytest.approx(10.4)
    assert r["layer hook"][4] == pytest.approx(12.4)          # the player needs 0.6 s
    assert r["insert 1 bar hot"][4] == pytest.approx(12.4)
    r = rows(49.84)                                           # 0.16 s away: too short for a hit too
    assert r["layer big hit"][4] == pytest.approx(12.16)
    assert rows(49.3)["layer hook"][4] == pytest.approx(10.7)


def test_no_hook_over_a_blend():
    r = rows(49.0, runs=[("blend", 9.0, 14.0)])
    assert r["layer hook"][0].endswith("stays)") and not r["insert 1 bar hot"][0].endswith("stays)")


def test_off_is_as_before(monkeypatch):
    monkeypatch.setattr(TI, "LEAD_TIMES", False)
    r = rows(49.6)
    assert r["layer hook"][4] == pytest.approx(10.4) and r["insert 1 bar hot"][4] == pytest.approx(10.4)


def test_older_passes(monkeypatch, tmp_path):
    import pickle
    from conductor.nn import conductor_net as CN
    monkeypatch.setattr(TI, "timeline", lambda rec: [(104.0, "horde", "major")])
    ms = [dict(src="a.jsonl@105", tg=105.0, mo=["old"], round=1), dict(src="held.jsonl@105", tg=105.0, mo=[], round=1),
          dict(src="a.jsonl@900", tg=900.0, mo=[], round=1), dict(src="a.jsonl@106", tg=106.0, mo=[], round=1, generated="x")]
    p = tmp_path / "moments.pkl"
    pickle.dump(ms, open(p, "wb"))
    miss = [("a.jsonl", [{"t": 100.0}, {"t": 200.0}]), ("held.jsonl", [{"t": 100.0}, {"t": 200.0}])]
    out, inf = CN.older_passes([str(p)], miss, {"held.jsonl"})
    (nm, got), = out.items()
    assert len(got) == 1 and got[0]["round"] == 0 and got[0]["mo"] == [(1.0, "horde", "major")] and got[0]["from pass"] == nm


def test_switches_are_checked():
    from conductor.nn import preflight as PF
    P = "CONDUCTOR_"
    assert PF.hits({P + "KILL_STANDOUT": "1", P + "FB_HITS": "1", P + "HIT_WEIGHT": "1"})
    assert not PF.hits({P + "KILL_STANDOUT": "1", P + "FB_HITS": "1", P + "HIT_WEIGHT": "1", P + "FB_HELD2": "1"})
    assert P + "LEAD_TIMES" in PF.LIVE_FLAGS and P + "FB_HELD2" not in PF.LIVE_FLAGS


def test_heard_from_the_start_of_a_blend():
    keep = ("keep", [{}], {}, [], 10.0, None, "keep")
    blend = ("x", [{"t1": 11.2}, {}], {}, [], 25.0, None, "own")          # starts 1.2 s on, lands 15 s on
    remix = ("r", [{}], {"layers": [{"t0": 10.7}]}, [], 10.0, None, "stem remix")
    empty = ("insert (none here, stays)", [{}], {}, [], 10.0, None, "insert")
    h = FB.heard_table([mom(50.5, [])], [[keep, blend, remix, empty]])[0, :, 0]
    assert h == pytest.approx([0, 1.2, 0.7, 0])


def test_a_moment_just_before_the_bar_gets_the_next_one():
    assert FB.open_moment(mom(49.8, [(0.1, "grabbed", "medium")]))[1] == pytest.approx(2.2)      # 0.3 s before the line at 50
    assert FB.open_moment(mom(49.6, [(0.2, "grabbed", "medium")]))[1] == pytest.approx(0.4)      # 0.6 s before it


def test_a_stretch_gone_round_twice_makes_the_song_due(monkeypatch):
    from conductor.nn import conductor_net as CN, loops as LP
    t = np.arange(0, 200, 0.2)
    plain = LP.stretches(t, ["s"] * len(t), t)                # playing on: never more than the stretch itself
    assert max(plain) <= LP.STRETCH_S + 0.6
    loop = LP.stretches(t, ["s"] * len(t), 100 + t % 29.0)    # round and round 29 s
    assert loop[-1] == pytest.approx(t[-1], abs=0.6)
    new = LP.stretches(t, ["s"] * 500 + ["b"] * 500, 100 + t % 29.0)
    assert new[499] > 90 and new[501] < 1
    monkeypatch.setattr(CN, "_meta", lambda: {"s": {"len": 200.0}})
    m = mom(100.0, [], song_s=70.0, stretch_s=64.0)
    monkeypatch.setattr(LP, "STUCK", False)
    assert CN.song_due(m) == -130.0
    monkeypatch.setattr(LP, "STUCK", True)
    assert CN.song_due(m) == 0.0 and CN.song_due(dict(m, stretch_s=32.0)) == -130.0
    assert CN.song_due(dict(m, pdec=30.0)) == -130.0          # a calm part: no fight to outlast
