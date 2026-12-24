import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from conductor.pcm import Minus, Pcm16, Spliced, pack

rng = np.random.default_rng(0)
Y = (rng.uniform(-1.3, 1.3, (5000, 2))).astype(np.float32)


def test_pcm16_reads_like_the_song():
    p = pack(Y)
    assert isinstance(p, Pcm16) and p.nbytes * 2 == Y.nbytes and len(p) == len(Y) and p.shape == Y.shape
    assert p[10:20].dtype == np.float32 and np.abs(p[:] - Y).max() < 3e-5 and np.abs(np.asarray(p) - Y).max() < 3e-5
    assert len(p[4990:6000]) == 10 and len(p[6000:]) == 0 and pack(None) is None and pack(p) is p
    assert np.all(pack(np.zeros((9, 2), np.float32))[:] == 0)


def test_spliced_is_the_old_full_copy():
    body, wash = rng.uniform(-1, 1, (700, 2)).astype(np.float32), rng.uniform(-1, 1, (300, 2)).astype(np.float32)
    for s0 in (0, 900, 4500, -250):
        for w in (None, wash):
            new = Y.copy()                                      # what players._route_data did until 2026-12-23
            lead, q = max(0, -s0), max(0, s0)
            if lead:
                new = np.concatenate([np.zeros((lead, 2), np.float32), new])
            n = min(len(body), len(new) - q)
            new[q:q + n] = body[:n]
            if w is not None:
                m = min(len(w), len(new) - q - n)
                new[q + n:q + n + m] += w[:m]
            s = Spliced(Y, q, body, w, lead)
            assert len(s) == len(new) and s.shape == new.shape
            assert np.allclose(s[:], new)
            for _ in range(60):
                a = int(rng.integers(0, len(new))); b = a + int(rng.integers(0, 1500))
                assert np.array_equal(s[a:b], s[:][a:b]) and len(s[a:b]) == len(new[a:b])
            x = s[q:q + 10]; x += 1                             # reading gives a copy: the blend itself stays as it was
            assert np.allclose(s[q:q + 10], new[q:q + 10])


def test_minus():
    d = Minus(Y, Y[:4000] * 0.5)
    assert len(d) == 4000 and np.allclose(d[100:200], Y[100:200] * 0.5)
