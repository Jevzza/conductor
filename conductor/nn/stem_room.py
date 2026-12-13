"""Is there room for a stem move here? (2026-12-12 user: "it ducks the melody when the song itself is ducking the drums and
the bass ... no audio was playing"; "sometimes it counteracts it".)

A song drops its own stems all the time. A cut on top of that leaves a hole, or takes out something that was already gone and
then hides its return. So every cut is checked against the song's own stems at the place it would play: what stays must still
carry the song, and what goes must actually be there. Used for the DJ moves (training and live) and the live stem rides."""
from __future__ import annotations

import os

import numpy as np

from .seam import MEL_DIR, SR, HOP

ON = os.environ.get("CONDUCTOR_STEM_ROOM", "0") == "1"     # opt-in per net, as the other move rules
STEP = 0.25                     # s per value
LEFT_DB = -12.0                 # what stays, against the song's usual loudness: below this it's a hole
GONE_DB = -14.0                 # a stem this far under its own usual level is out: the song ducks it itself
STEMS = ("drums", "bass", "top")
_C: dict = {}


def curves(key: str):
    """(power of drums / bass / top every STEP s (3, n), the song's usual full-mix power, each stem's usual power), or None."""
    if key in _C:
        return _C[key]
    p = os.path.join(MEL_DIR, key + ".npy")
    try:
        a = np.asarray(np.load(p, mmap_mode="r"), np.float32)
    except (OSError, ValueError):
        return None
    e = (a * a).sum(1)                                           # (3, T)
    k = STEP * SR / HOP
    n = int(e.shape[1] / k)
    c = np.concatenate([np.zeros((3, 1)), np.cumsum(e, 1, dtype=np.float64)], 1)
    ix = np.round(np.arange(n + 1) * k).astype(int)
    P = (np.diff(c[:, ix], axis=1) / np.diff(ix)).astype(np.float32)
    P = np.stack([np.convolve(np.pad(r, 1, mode="edge"), (.25, .5, .25), "valid") for r in P])   # between single hits
    mix = float(np.percentile(P.sum(0), 60)) + 1e-9
    use = [float(np.percentile(r, 70)) + 1e-9 for r in P]
    if len(_C) > 1200:
        _C.clear()
    _C[key] = (P, mix, use)
    return _C[key]


def _run(x, n: int) -> bool:
    """n values in a row true?"""
    k = 0
    for v in x:
        k = k + 1 if v else 0
        if k >= n:
            return True
    return False


def clash(key: str, at: float, dur: float, levels) -> str | None:
    """Setting (drums, bass, top) to `levels` from song time `at` for `dur` s: "hole" = next to nothing left to hear,
    "gone" = the song has that stem out itself there; None = fine."""
    c = curves(key)
    if c is None:
        return None
    P, mix, use = c
    i = max(0, int(at / STEP))
    X = P[:, i:max(i + 2, int((at + dur) / STEP))]
    if X.shape[1] < 2:
        return None
    g = np.asarray(levels, np.float32)
    left = (g[:, None] ** 2 * X).sum(0)
    n = 3 if X.shape[1] >= 3 else 2                              # 0.75 s of it
    low = 10 * np.log10(left / mix + 1e-9) < LEFT_DB
    if _run(low & (left < 0.5 * X.sum(0)), n):                   # and the cut is what makes it so
        return "hole"
    cut = [s for s in range(3) if g[s] < 0.5]
    if cut and all(use[s] <= 0.02 * mix for s in cut):           # the song hardly has that stem at all
        return "gone"
    for s in cut:
        if use[s] > 0.02 * mix:
            if (10 * np.log10(X[s] / use[s] + 1e-9) < GONE_DB).mean() >= 0.25:
                return "gone"
    return None


def move_clash(key: str, p: float, gains: dict, dec: float) -> str | None:
    """The same for a stem move as the net offers it: {stem: [(clip time, gain), ...]}, the decision at song time p."""
    ts = sorted({float(t) for v in gains.values() for t, _ in v if dec - 3 <= t <= dec + 40})
    if len(ts) < 2:
        return None
    for a, b in zip(ts, ts[1:]):
        if b - a < 0.3 or b <= dec:
            continue
        a = max(a, dec)
        m = 0.5 * (a + b)
        lv = [float(np.interp(m, [x[0] for x in gains[s]], [x[1] for x in gains[s]])) if gains.get(s) else 1.0 for s in STEMS]
        if min(lv) < 0.7:
            r = clash(key, p + a - dec, b - a, lv)
            if r:
                return r
    return None
