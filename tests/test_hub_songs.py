import os, sys, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from conductor import net_director as N


def _d(shares, down=()):
    d = N.NetDirector.__new__(N.NetDirector)
    ts = [types.SimpleNamespace(path=str(i), title=str(i)) for i in range(len(shares))]
    d.lib, d.downvotes = types.SimpleNamespace(tracks=ts), types.SimpleNamespace(has=lambda t: int(t.path) in down)
    d._calm_s = lambda t: shares[int(t.path)]
    return [int(t.path) for t in ts if d._calm_song(t)]


def test_hub_songs():
    assert _d([.9, .2, .5, .4]) == [0, 2]                 # only the calm ones, however few
    assert _d([.1, .4, .3]) == [1]                        # none calm enough: the one with the calmest parts
    assert _d([.1, .4, .3], down={1}) == [2]              # ... never a downvoted one
    assert _d([0., 0.]) == []                             # nothing calm at all: as before (it plays on)


def _hub(monkeypatch, go, calm_now):
    """What the net plays in the hub with a calm / too intense song on: its "move now?" says go."""
    import numpy as np
    monkeypatch.setenv("CONDUCTOR_MOVE_NOW", "1")
    d = N.NetDirector.__new__(N.NetDirector)
    d._net, d.soft, d._leave, d._last_accent = [types.SimpleNamespace(tiers=False)], None, None, 0.0
    d._hub_calm, d._hub_ok = (lambda m: True), (lambda c, m: c[5] == "calm")
    said = []
    d._cue = lambda c, *a: said.append(c[0]) or None
    d._n, d._last_move = 0, 0.0
    here = "calm" if calm_now else "loud"
    cands = [("stay", [], None, None, 0.0, here, "stay"), ("to calm", [], None, None, 0.0, "calm", "2-bar blend"),
             ("to loud", [], None, None, 0.0, "loud", "2-bar blend")]
    d._free({"key": here, "go": go}, cands, np.array([0.0, 1.0, 9.0]), 1.0, 0.0, False, lambda **k: None, lambda c: c[0], lambda c: c[6],
            {"calm": {"title": "c"}, "loud": {"title": "l"}})
    return said


def test_hub_calm_song_plays_on_unless_the_net_wants_to_move(monkeypatch):
    assert _hub(monkeypatch, -1.0, True) == []            # 2026-12-28: it was never asked and moved 5 times a minute
    assert _hub(monkeypatch, 1.0, True) == ["to calm"]
    assert _hub(monkeypatch, -1.0, False) == ["to calm"]  # a song too intense for the hub: left at once
