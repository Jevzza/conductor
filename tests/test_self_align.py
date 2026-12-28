"""Joins inside one song are lined up on the sound itself."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from conductor import routes as R

SR, BEAT = R.SR, 0.5


def _song(shift_ms, same=True, bars=24):
    """Eight bars of drums, then the same drums again `shift_ms` off the grid (or other ones)."""
    rng = np.random.default_rng(3)
    y = np.zeros((int(bars * 4 * BEAT * SR), 2), np.float32)
    hits = [rng.normal(0, 1, 3000) * np.exp(-np.arange(3000) / 500) for _ in range(16)]
    other = [rng.normal(0, 1, 3000) * np.exp(-np.arange(3000) / 500) for _ in range(16)]
    for start, off, hs in ((0.0, 0.0, hits), (16.0, shift_ms / 1000, hits if same else other)):
        for k in range(32):
            i = int(round((start + off + 0.05 + k * BEAT) * SR))
            y[i:i + 3000] += hs[k % 16][:, None].astype(np.float32)
    return y


@pytest.mark.parametrize("ms", [-8.0, -3.4, 0.0, 0.5, 5.0])
def test_finds_the_offset(monkeypatch, ms):
    y = _song(ms)
    monkeypatch.setattr(R, "_stem", lambda t, kind="rhythm": y)
    assert R.self_lag(NS(path="a"), 0.0, 16.0, BEAT) == pytest.approx(ms / 1000, abs=1.5 / SR)


def test_other_drums_are_left_alone(monkeypatch):
    y = _song(5.0, same=False)
    monkeypatch.setattr(R, "_stem", lambda t, kind="rhythm": y)
    assert R.self_lag(NS(path="a"), 0.0, 16.0, BEAT) is None


def test_same_song():
    a = NS(path="a")
    assert R.same_song(a, a) and R.same_song(a, NS(path="a"))
    assert not R.same_song(a, NS(path="b")) and not R.same_song(NS(), NS())
