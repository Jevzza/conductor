"""Can two pieces of music run on one beat here? The net's layered blends ask this before they are offered.

2026-12-12 user: "some of the AI blends are completely off beat, like some of the elements within them". The old
director only layered two songs (or two parts of one) when both grids were steady, their tempos met and they could be
locked beat for beat. The net's moves skipped all of it, so the player ran the layers free. Same tests here, from the
songs' drum-fitted grids (conductor/beatgrid.py), so training and the live net ask the same question of the same data."""
from __future__ import annotations

import numpy as np

TEMPO_TOL = 0.03                      # log2: ~2 % (routes.tempo_match)
PHASE_S = 0.035                       # the lock starts both bar lines together: they must sit on their beats alike
_M: dict = {}


class _K:
    """What grid.py needs of a track, by song key."""
    def __init__(self, key):
        self.path, self.beats, self.segments = "beatlock:" + key, [], []


def _grid(key: str):
    from .. import beatgrid, grid
    g = beatgrid.load(key)
    if g is not None and "beatlock:" + key not in grid._FITS:
        grid._FITS["beatlock:" + key] = g["fits"]
    return g


def steady(key: str, a: float, b: float) -> bool:
    from .. import beatgrid
    q = (key, round(a, 1), round(b, 1))
    if q not in _M:
        if len(_M) > 400000:
            _M.clear()
        g = _grid(key)
        _M[q] = g is not None and beatgrid.steady(g, a, b)
    return _M[q]


def lock(ka: str, ta: float, kb: str, tb: float, dur: float) -> bool:
    """Song ka from ta and song kb from tb can play together for dur seconds, beat on beat."""
    from .. import grid
    if not (steady(ka, ta, ta + dur * 1.05) and steady(kb, tb, tb + dur)):
        return False
    A, B = _K(ka), _K(kb)
    fa, fb = grid.fit_at(A, ta), grid.fit_at(B, tb)
    if fa is None or fb is None:
        return False
    r = abs(np.log2(fa["period"] / fb["period"]))
    if abs(r - round(r)) >= TEMPO_TOL:
        return False
    off = lambda f, t: (t - f["t0"] + f["period"] / 2) % f["period"] - f["period"] / 2
    if abs(off(fa, ta) - off(fb, tb)) > PHASE_S:
        return False
    return grid.warp_positions(A, ta, B, tb, int(dur * 100), 100) is not None
