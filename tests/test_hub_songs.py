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
