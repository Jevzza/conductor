"""2026-12-23: one bar of drums between intense parts of a song, and 4 bars or more into another song. No graphics card, no real songs."""
import os
_ENV = dict(os.environ)
os.environ.update(CUDA_VISIBLE_DEVICES="-1", **{"CONDUCTOR_" + k: "1" for k in (
    "FB_ONE_ANSWER", "FB_HELD2", "TIERS", "FREE", "STATE_IN", "FB_FILL", "FB_INTRO", "FILL_JOIN", "SONG_INTRO")})
import random
import types
import numpy as np
import pytest
from conductor.nn import feedback as FB, gpu_routes as GR
os.environ.clear()
os.environ.update(_ENV)                                   # the switches are read on import: the other tests keep theirs

BAR = 2.0


@pytest.fixture(autouse=True)
def switches(monkeypatch):
    if not (GR.FILL_JOIN and GR.SONG_INTRO and FB.FILL and FB.INTRO):
        pytest.skip("the modules were loaded without the switches (run this file on its own)")
    db = np.arange(0, 200, BAR)
    st = lambda: {"db": db, "beats": np.arange(0, 200, BAR / 4), "len": 200.0, "sec": [(0, 200, "horde", .9)], "hooks": [], "build_into": {}}
    monkeypatch.setattr(GR, "struct", lambda: {"a": st(), "b": st()})
    monkeypatch.setattr(GR, "_lock", lambda *a: True)
    monkeypatch.setattr(GR, "callout", lambda k, kind, m: (50.0, 1.0, "drums") if kind == "fill" else None)


def join(kb, style):
    return GR.join({"key": "a", "t0": 0.0, "at": 90.0}, "a", kb, 150.0, 12.0, style, "lead", random.Random(1))


def test_fill_lands_after_one_bar_inside_the_song():
    segs, land, used = join("a", "fill1")
    assert used == "fill1" and abs(land - 12.0 - BAR) < 1e-6 and GR.is_lead("fill1")
    assert segs[-1]["at"] == 150.0 and any(abs(s["t1"] - land) < 1e-6 and s["at"] == 50.0 for s in segs)   # the fill ends on the landing


def test_another_song_gets_four_bars():
    for s in range(12):
        _, land, used = GR.join({"key": "a", "t0": 0.0, "at": 90.0}, "a", "b", 150.0, 12.0, "rise*", "lead", random.Random(s))
        assert used == "strip4" and abs(land - 12.0 - 4 * BAR) < 1e-6


def test_points():
    t, f = True, False
    v = types.SimpleNamespace(inside=np.array([[f, t, t, t]]), same=np.array([[f, t, t, t]]), needed=np.array([[f, t, t, f]]),
                              now=np.array([[4]]), fill=np.array([[f, t, f, f]]), boss=np.array([[f]]), music=np.array([[f, t, t, t]]),
                              change=np.array([[f, t, t, f]]), bars=np.array([[0., 1., 4., 1.]]))
    when, win, lose = FB._NEW_FILL[0][2](v)
    assert when.all() and win.tolist() == [[f, t, f, f]] and lose.tolist() == [[f, f, t, f]]
    assert FB._NEW_INTRO[0][2](v)[2].tolist() == [[f, t, f, f]]


def test_the_results_screen_stays_intense(monkeypatch):
    from conductor.nn import mark_reward as MR, mission_end as ME
    e = {"t_v": 100.0, "t_r": 107.0, "t_out": 147.0, "unseen": False}
    lv = lambda stay: (monkeypatch.setattr(ME, "STAY", stay), ME.level({"tg": 130.0}, e, np.zeros(96, np.float32)))[1]
    assert (lv(True)[:60] == 3.0).all() and lv(False)[40] < 1.0          # 120..144 s: full until it closes / eased out before
    kinds = {"calm": [("calm", 10.0)], "drop": [("drop", 10.0)], "none": [("nothing", 10.0)], "keep": []}
    monkeypatch.setattr(MR, "kinds_of", lambda c, row, dec: kinds[c])
    cands = [["keep", "calm", "drop", "none"]]
    def sc(tg, stay):
        monkeypatch.setattr(ME, "STAY", stay)
        return ME.score([{"src": f"r@{tg}", "tg": tg}], cands, np.zeros((1, 4, 6)), 10.0, {"r": [e]})[0][0]
    assert sc(127.0, False)[1] > 0 > sc(127.0, True)[1]                   # calm 20 s in: was the win, now loses
    assert sc(140.0, True)[1] < 0 and sc(140.0, True)[3] < 0 and sc(140.0, True)[0] == 0
    assert sc(107.0, True)[2] > 0 > sc(107.0, True)[0]                    # the drop on the results screen still wins


def test_a_song_just_begun_is_not_left():
    t, f = True, False
    def lose(song_s, fits_inside=t, late=0.0, misfit=t):
        b = lambda x: np.array([[x]])
        v = types.SimpleNamespace(misfit_now=b(misfit), need_now=b(f), ran_into=b(f), ending=b(f), hub_leave=b(f), late=b(late), song_s=b(song_s),
                                  inside=np.array([[f, t, f]]), loop_ok=np.array([[f, f, f]]), ran_fit=np.array([[f, f, f]]),
                                  right=np.array([[f, fits_inside, t]]), change=np.array([[f, f, t]]), music=np.array([[f, t, t]]))
        when, _, l = FB._NEW_BEGUN[0][2](v)
        return (when * l)[0].tolist()
    assert lose(30.0) == [0, 0, 1] and lose(75.0) == [0, 0, 0.5] and lose(95.0) == [0, 0, 0]
    assert lose(30.0, fits_inside=f) == [0, 0, 0] and lose(30.0, late=1.0) == [0, 0, 0]       # nothing here fits / the song is due
    assert lose(30.0, fits_inside=f, misfit=f) == [0, 0, 1]                                   # it fits as it plays
