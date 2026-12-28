"""One beat grid per song, fitted to its separated drums. 2026-12-12 user: "yeah fix the beat grid in the songs".

Before: two beat trackers mixed section by section (tempo.py), then a line fitted to every section on its own (grid.py).
The bar lines moves start on and the beats blends lock to disagreed (1 bar line in 4 was 80+ ms off the drums' beat).

Here the song is cut into as few constant-tempo pieces as its drums need (most produced music is one piece). Each piece is
a line t = t0 + k * period whose tempo and phase put the drum hits on the beat / half / quarter subdivisions, with the neural
tracker (Beat This!) saying which subdivision is THE beat and which beat is the bar. A grid carries on straight through
breakdowns. Every stretch also gets an error: how far the drums around it really sit off the line.

Cached in cache/beatgrid/<key>.json. Made during song processing (ingest) and by tempo.apply_all for a song without one, so
new playlists get it too. Runs on the GPU when there is one.   python -m conductor.beatgrid [--force] [--limit n]"""
from __future__ import annotations

import json
import os

import numpy as np

from . import pathmap

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERSION = 4
ON = os.environ.get("CONDUCTOR_BEATGRID", "1") == "1"
WIN, HOP_W = 8.0, 2.0            # the drums are compared with the line in 8 s windows, every 2 s
MAX_OFF = 0.018                  # a piece is split when its drums drift further off the line than this
OK_OFF, OK_COH = 0.020, 0.35     # a window is trusted: drums this close to the line, and this tightly on it
MIN_PIECE = 12.0
_G: dict = {}


def _dev():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def onsets(path: str):
    """(times, weights) of the hits in an audio file: peaks of a 4-band log spectral flux, timed to ~2 ms."""
    import soundfile as sf
    import torch
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    dur = len(y) / sr
    d = _dev()
    x = torch.from_numpy(y.mean(1)).to(d)
    k = max(1, round(sr / 22050))
    if k > 1:
        x = x[: len(x) // k * k].view(-1, k).mean(1)
        sr = sr / k
    hop, n = 64, 512
    if len(x) < 4 * n:
        return np.zeros(0), np.zeros(0), dur
    S = torch.stft(x, n, hop, window=torch.hann_window(n, device=d), center=True, return_complex=True).abs()
    f = torch.linspace(0, sr / 2, S.shape[0], device=d)
    ref = S.amax() + 1e-9
    flux = 0
    for lo, hi, w in ((20, 150, 1.5), (150, 800, 1.0), (800, 4000, 1.0), (4000, 11000, 0.7)):
        b = torch.log1p(300 * S[(f >= lo) & (f < hi)].mean(0) / ref)
        flux = flux + w * torch.clamp(b[3:] - b[:-3], min=0)
    flux = torch.cat([torch.zeros(2, device=d), flux, torch.zeros(1, device=d)])
    m = torch.nn.functional.max_pool1d(flux[None, None], 25, 1, 12)[0, 0]            # the biggest within +-35 ms
    loc = torch.nn.functional.avg_pool1d(flux[None, None], 689, 1, 344, count_include_pad=False)[0, 0]   # +-1 s
    i = torch.nonzero((flux >= m) & (flux > 1.5 * loc) & (flux > 0.06 * flux.max()))[:, 0]
    i = i[(i > 0) & (i < len(flux) - 1)]
    a, b, c = flux[i - 1], flux[i], flux[i + 1]
    t = (i + 0.5 * (a - c) / (a - 2 * b + c - 1e-9)) * hop / sr
    t = t + 0.006                                                # the window hears an attack 4-7 ms before it happens
    return t.double().cpu().numpy(), flux[i].double().cpu().numpy(), dur


HARM = ((1, 0.35), (2, 0.8), (4, 1.0))        # beat, half, quarter of a beat: hits on any of them agree with the line


def _line(t, w, nt, nw, p0: float, span: float = 0.03, step: float = 0.02):
    """Best (period, t0, score) for hits t (weights w) and neural beats nt: the score counts how well they sit on it."""
    import torch
    d = _dev()
    T, W = torch.tensor(t, device=d), torch.tensor(w / (w.sum() + 1e-9), device=d)
    N, V = torch.tensor(nt, device=d), torch.tensor(nw / (nw.sum() + 1e-9), device=d)
    lo = min(nt[0] if len(nt) else 1e9, t[0] if len(t) else 1e9)
    hi = max(nt[-1] if len(nt) else 0, t[-1] if len(t) else 0)
    mid = 0.5 * (lo + hi)
    L = max(8.0, hi - lo)
    n = int(min(6000, max(60, 2 * span * L / p0 / step)))            # steps: 0.02 of a beat at the far ends
    P = p0 * (1 + torch.linspace(-span, span, n, device=d, dtype=torch.float64))
    for rnd in range(2):
        C = [torch.zeros(len(P), dtype=torch.complex128, device=d) for _ in HARM]
        k_ = max(16, int(3e6 / len(P)))                          # ~3 million terms at a time: small and quick
        for s in range(0, len(t), k_):
            x1 = torch.remainder((T[s:s + k_] - mid) / P[:, None], 1.0).float() * (2 * np.pi)   # the phase in full precision
            w1 = W[s:s + k_].float()
            for q, (h, _) in enumerate(HARM):
                C[q] += torch.complex((w1 * torch.cos(h * x1)).sum(1), -(w1 * torch.sin(h * x1)).sum(1))
        Z = (V * torch.exp(-2j * np.pi * (N - mid) / P[:, None])).sum(1) if len(nt) else torch.zeros(len(P), dtype=torch.complex128, device=d)
        x = torch.arange(0, 1, 1 / 192, device=d, dtype=torch.float64)   # phase as a fraction of a beat
        S = 1.2 * (Z[:, None] * torch.exp(2j * np.pi * x)).real
        for (h, a), z in zip(HARM, C):
            S = S + a * (z[:, None] * torch.exp(2j * np.pi * h * x)).real
        j = int(S.argmax())
        pi, xi = j // len(x), j % len(x)
        if rnd == 0:
            st = float(P[1] - P[0])
            P = P[pi] + torch.linspace(-1.5 * st, 1.5 * st, 61, device=d, dtype=torch.float64)
    return float(P[pi]), mid + float(x[xi]) * float(P[pi]), float(S.max())


def _windows(t, w, p, t0, a, b):
    """[(centre, how far the drums sit off the line (s), how tightly, hits)] every 2 s of [a, b]."""
    out = []
    c = a + WIN / 2
    while c <= max(b - WIN / 2, a + WIN / 2) + 1e-6:
        i = (t >= c - WIN / 2) & (t < c + WIN / 2)
        if i.sum() >= 6:
            ph = (t[i] - t0) / p
            z4 = np.sum(w[i] * np.exp(2j * np.pi * 4 * ph)) / w[i].sum()
            z2 = np.sum(w[i] * np.exp(2j * np.pi * 2 * ph)) / w[i].sum()
            o2, o4 = np.angle(z2) / (4 * np.pi) * p, np.angle(z4) / (8 * np.pi) * p
            if abs(z2) >= abs(z4) * 0.8 or abs(o2) > p / 10:      # the half-beat phase says which quarter; refine on quarters
                off, coh = o2, abs(z2)
                if abs(z4) > 0.5 and abs(o2 - o4) < p / 16:
                    off = o4
            else:
                off, coh = o4, abs(z4)
            out.append((c, float(off), float(coh), int(i.sum())))
        else:
            out.append((c, 0.0, 0.0, int(i.sum())))
        c += HOP_W
    return out


def _judge(W, nt, p, t0):
    """The windows with the neural beats' view added: [centre, off ms, tightness, hits, neural off ms, neural tightness]."""
    out = []
    for x in W:
        z = nt[(nt >= x[0] - WIN) & (nt < x[0] + WIN)]
        z = np.mean(np.exp(2j * np.pi * (z - t0) / p)) if len(z) >= 8 else 0j
        out.append([round(x[0], 2), round(1000 * x[1], 1), round(x[2], 3), x[3],
                    round(1000 * float(np.angle(z)) / (2 * np.pi) * p, 1), round(float(abs(z)), 3)])
    return out


def _carry(ps, t, w, nt):
    """2026-12-12 user: a section whose BPM can't be determined uses the last BPM that was clear, else the most used one.
    ps: pieces (a, b, t0, p, ...) -> the same with unclear pieces taken over by their neighbour's line, and
    neighbours on one line joined."""
    sure = []
    for q in ps:
        st = [_state(x) for x in _judge(_windows(t, w, q[3], q[2], q[0], q[1]), nt, q[3], q[2])]
        sure.append(len(st) > 0 and st.count(1) >= 0.4 * len(st))
    if not any(sure):                                            # nothing clear anywhere: the most used tempo carries the song
        if len(ps) == 1:
            return [(q[0], q[1], q[2], q[3]) for q in ps]
        use = {}
        for q in ps:
            use[round(60 / q[3])] = use.get(round(60 / q[3]), 0) + q[1] - q[0]
        most = max(use, key=use.get)
        main = max((i for i, q in enumerate(ps) if round(60 / q[3]) == most), key=lambda i: ps[i][1] - ps[i][0])
        sure = [i == main for i in range(len(ps))]
    use = {}
    for q, s_ in zip(ps, sure):
        if s_:
            k = round(60 / q[3])
            use[k] = use.get(k, 0) + q[1] - q[0]
    most = max(use, key=use.get)
    out = []
    for i, q in enumerate(ps):
        if sure[i]:
            line = (q[2], q[3])
        elif _own(nt, q, out[-1][3] if out and any(sure[:i]) else 60.0 / most):
            line = (q[2], q[3])                                  # loose, but plainly at a tempo of its own
        elif out and any(sure[:i]):
            line = (out[-1][2], out[-1][3])                      # the last clear one, carried straight on
        else:                                                    # before anything clear: the most used tempo, counted back
            n = next((ps[j] for j in range(i + 1, len(ps)) if sure[j] and round(60 / ps[j][3]) == most),
                     next(ps[j] for j in range(i + 1, len(ps)) if sure[j]))
            line = (n[2], n[3])
        if out:                                                  # the same line as the piece before: one piece
            a, _, t1, p1 = out[-1]
            k = lambda c: abs(((c - line[0]) / line[1] - (c - t1) / p1 + 0.5) % 1 - 0.5) * p1
            if abs(line[1] / p1 - 1) < 0.002 and k(q[0]) < 0.012 and k(q[1]) < 0.02:
                big = line if sure[i] and q[1] - q[0] > out[-1][1] - a else (t1, p1)
                out[-1] = (a, q[1]) + big
                continue
        out.append((q[0], q[1]) + line)
    good = lambda a, b, t0, p: sum(_state(x) for x in _judge(_windows(t, w, p, t0, a, b), nt, p, t0))
    for i, (a, b, t0, p) in enumerate(out):                      # joined pieces: one fit over all of it, when that's better
        if (a, b) in {(q[0], q[1]) for q in ps}:
            continue
        x, y = (t >= a) & (t < b), (nt >= a) & (nt < b)
        p2, t2, _ = _line(t[x], w[x], nt[y], np.ones(int(y.sum())), p, 0.004)
        if good(a, b, t2, p2) >= good(a, b, t0, p):
            out[i] = (a, b, t2, p2)
    return out


def _own(nt, q, p_last: float) -> bool:
    """The neural beats run steadily through this piece at a tempo that isn't p_last (nor its half / double)."""
    d = np.diff(nt[(nt >= q[0]) & (nt < q[1])])
    if len(d) < 12:
        return False
    lo, m, hi = np.percentile(d, (25, 50, 75))
    r = abs(np.log2(m / p_last))
    return (hi - lo) / m < 0.08 and abs(r - round(r)) > 0.04


def _span(nt, med: float):
    """The beat length over 8-beat stretches: single gaps come rounded to 20 ms, up to 4 % off at a fast tempo."""
    if len(nt) < 17:
        return None
    s = (nt[8:] - nt[:-8]) / 8
    s = s[np.abs(s / med - 1) < 0.06]
    return float(np.median(s)) if len(s) >= 8 else None


def _octaves(ps, downs):
    """One section counted double against the rest of the song: back to the song's own pulse."""
    use = {}
    for a, b, _, p in ps:
        use[round(60 / p)] = use.get(round(60 / p), 0) + b - a
    main = 60 / max(use, key=use.get)
    downs, out = np.asarray(downs, np.float64), []
    for a, b, t0, p in ps:
        if abs(p / (2 * main) - 1) < 0.02 and p / 2 >= 0.3:      # half time against the song: count it like the rest
            p /= 2
        elif p < 0.315 and p < 0.75 * main or abs(2 * p / main - 1) < 0.02:
            p *= 2
            d = downs[(downs >= a) & (downs < b)] if len(downs) else downs
            on = lambda c: float(np.sum(np.abs(((d - c) / p + 0.5) % 1 - 0.5) < 0.15))
            t0 = t0 if on(t0) >= on(t0 + p / 2) else t0 + p / 2
        out.append((a, b, t0, p))
    return out


def _cuts(ps, t, w, nt):
    """The change of tempo where it happens: each boundary slid over +-12 s with both lines fixed."""
    ps = [list(q) for q in ps]
    for l, r in zip(ps, ps[1:]):
        c0 = l[1]
        lo, hi = max(l[0] + 6, c0 - 12), min(r[1] - 6, c0 + 12)
        if hi <= lo:
            continue
        x, y = (t >= lo) & (t < hi), (nt >= lo) & (nt < hi)
        if x.sum() + y.sum() < 12:
            continue
        ph = lambda v, q, h: np.cos(2 * np.pi * h * (v - q[2]) / q[3])
        tl, tr = w[x] * ph(t[x], l, 4), w[x] * ph(t[x], r, 4)
        nl, nr = ph(nt[y], l, 1), ph(nt[y], r, 1)
        W = float(w[x].sum()) + 1e-9
        sc = lambda c: (np.where(t[x] < c, tl, tr).sum() / W + np.where(nt[y] < c, nl, nr).sum() / max(1, y.sum())) / 2
        cs = np.arange(lo, hi + 1e-6, 0.5)
        v = [sc(c) for c in cs]
        if max(v) > sc(c0) + 0.1:
            l[1] = r[0] = float(cs[int(np.argmax(v))])
    return [tuple(q) for q in ps]


def _pieces(t, w, nt, nw, a, b, p0, depth=0, span=False):
    """Constant-tempo pieces [(start, end, t0, period, windows)] of [a, b]."""
    i, j = (t >= a) & (t < b), (nt >= a) & (nt < b)
    if i.sum() < 8 and j.sum() < 8:
        return []
    loc = np.diff(nt[j])
    loc = loc[(loc > 0.6 * p0) & (loc < 1.6 * p0)]
    pc = float(np.median(loc)) if len(loc) >= 8 and depth else p0
    if span and len(loc) >= 8 and depth:
        pc = _span(nt[j], pc) or pc
    p, t0, sc = _line(t[i], w[i], nt[j], nw[j], pc, 0.03 if b - a > 30 else 0.045)
    W = _windows(t[i], w[i], p, t0, a, b)
    J = _judge(W, nt[j], p, t0)                                  # drums, or the neural beats where there are none
    good = [x for x in J if x[2] >= OK_COH and x[3] >= 6 or x[5] >= 0.6]
    bad = sum(abs(x[1]) > 1000 * MAX_OFF if x[2] >= OK_COH and x[3] >= 6 else abs(x[4]) > 45 or x[5] < 0.8 for x in good)
    if b - a < 2 * MIN_PIECE or depth >= 5 or bad <= max(1, 0.06 * len(good)):
        return [(a, b, t0, p, W, sc)]
    best = None                                                  # split where the two halves fit best on their own
    cuts = np.linspace(a + MIN_PIECE, b - MIN_PIECE, min(24, max(3, int((b - a - 2 * MIN_PIECE) / 4) + 1)))
    for c in cuts:
        s = 0.0
        for u, v in ((a, c), (c, b)):
            i2, j2 = (t >= u) & (t < v), (nt >= u) & (nt < v)
            if i2.sum() >= 6 or j2.sum() >= 6:
                s += _line(t[i2], w[i2], nt[j2], nw[j2], pc, 0.03, 0.06)[2] * (v - u)
        if best is None or s > best[0]:
            best = (s, c)
    if best[0] / (b - a) < sc * 1.02:                            # cutting doesn't help: it's loose playing, not a tempo change
        return [(a, b, t0, p, W, sc)]
    return (_pieces(t, w, nt, nw, a, best[1], p0, depth + 1, span) + _pieces(t, w, nt, nw, best[1], b, p0, depth + 1, span))


def _repeats(t, w, beats, k: int) -> float:
    """How strongly the drum accents repeat every k beats (per quarter beat, the beat's own pattern taken out)."""
    q = np.interp(t, beats, np.arange(len(beats))) * 4
    a = np.zeros(4 * len(beats) + 8)
    np.add.at(a, np.round(q).astype(int), w)
    for j in range(4):
        a[j::4] -= a[j::4].mean()
    return float((a[:-4 * k] * a[4 * k:]).sum() / ((a * a).sum() + 1e-9))


def _bars(beats, downs, strength, t=None, w=None):
    """Index of each bar line: 4 (or 3) beats a bar, following the neural downbeats; a bar only changes length when
    they insist."""
    n, arr = len(beats), np.asarray(beats)
    em = np.zeros(n)
    for d, s in zip(downs, strength):
        k = int(np.argmin(np.abs(arr - d)))
        if abs(arr[k] - d) < 0.12:
            em[k] += s
    best = None
    for M in (4, 3):
        V, B = np.full((n, M), -1e9), np.zeros((n, M), int)
        score = lambda k: np.array([em[k]] + [-0.5 * em[k]] * (M - 1))
        V[0] = score(0)
        for k in range(1, n):
            stay = np.roll(V[k - 1], 1)                          # beat-in-bar + 1
            j = int(np.argmax(V[k - 1]))
            jump = V[k - 1][j] - 5.0
            B[k] = np.where(stay >= jump, (np.arange(M) - 1) % M, j)
            V[k] = np.maximum(stay, jump) + score(k)
        tot = float(V[-1].max())
        s = int(np.argmax(V[-1]))
        idx = []
        for k in range(n - 1, -1, -1):
            if s == 0:
                idx.append(k)
            s = B[k][s]
        tot /= max(1e-6, float(em.sum()))                        # share of the downbeats this metre explains
        if best is None or tot > best[0] + 0.15:
            if M == 3:                                           # "a downbeat on nearly every beat" says nothing about 3
                r = np.round(np.diff(np.interp(downs, arr, np.arange(n)))).astype(int)
                n3, n4 = int(np.isin(r, (3, 6, 12)).sum()), int(np.isin(r, (4, 8)).sum())
                if n4 > n3 or n3 < 0.35 * max(1, len(r)) and t is not None and len(t) > 50 and \
                        _repeats(t, w, arr, 4) > _repeats(t, w, arr, 3):
                    continue
            best = (tot, M, idx[::-1])
    return best[2], best[1]


def compute(drums: str, beats, downbeats, strength=None) -> dict | None:
    """The grid from the drums file (or the song itself when it has no stems) and the neural beats / downbeats."""
    nt0 = np.asarray(beats, np.float64)
    if len(nt0) < 16:
        return None
    t, w, dur = onsets(drums)
    if len(t):
        w = np.minimum(w, np.percentile(w, 95))
    med = float(np.median(np.diff(nt0)))
    sp, got = _span(nt0, med), None
    for raw in [med] + ([sp] if sp and abs(sp / med - 1) > 0.01 else []):   # both ways of reading the tempo; the better fit stays
        p0, nt = raw, nt0
        while p0 > 0.9:                                          # below 67 BPM: count the half beats
            p0 /= 2
        if p0 < raw * 0.75:
            nt = np.sort(np.concatenate([nt, (nt[1:] + nt[:-1]) / 2]))
        while p0 < 0.3:                                          # above 200 BPM: every other beat
            p0 *= 2
        ps = _pieces(t, w, nt, np.ones(len(nt)), 0.0, dur, p0, span=raw is not med)
        if not ps:
            continue
        fit_ = lambda q_: (lambda v: v.count(1) / max(1, len(v)))(
            [_state(x) for q in q_ for x in _judge(_windows(t, w, q[3], q[2], q[0], q[1]), nt, q[3], q[2])])
        own = [tuple(q[:4]) for q in ps]
        ps = _carry(ps, t, w, nt)
        if fit_(ps) < fit_(own) - 0.05:                          # the sections' own tempos hold better: they were clear enough
            ps = own
        ps = _cuts(_octaves(ps, downbeats), t, w, nt)
        # no holes: a stretch with nothing to go by keeps the last tempo
        ps = [(0.0 if i == 0 else q[0], ps[i + 1][0] if i + 1 < len(ps) else dur, q[2], q[3]) for i, q in enumerate(ps)]
        st = [_state(x) for a, b, t0, p in ps for x in _judge(_windows(t, w, p, t0, a, b), nt, p, t0)]
        good_ = st.count(1) / max(1, len(st))
        if got is None or good_ > got[0] + 1e-9:
            got = (good_, ps, nt)
    if got is None:
        return None
    _, ps, nt = got
    out, fits, win = [], [], []
    for a, b, t0, p in ps:
        W = _windows(t, w, p, t0, a, b)
        k = np.arange(np.ceil((a - t0) / p - 1e-6), np.floor((b - t0) / p + 1e-6) + 1)
        g = t0 + k * p
        g = g[(g >= 0) & (g < dur)]
        if out and len(g):                                       # no half-length beat where two pieces meet
            g = g[g > out[-1] + 0.6 * p]
        out += g.tolist()
        good = [x for x in W if x[2] >= OK_COH and x[3] >= 6]
        res = 1000 * float(np.median([abs(x[1]) for x in good])) if good else 99.0
        fits.append({"start": round(a, 4), "end": round(b, 4), "t0": float(t0), "period": float(p), "refined": True, "folded": True,
                     "resid_ms": round(res, 2), "n": len(g)})
        win += _judge(W, nt, p, t0)
    out = np.array(out)
    st = list(strength) if strength is not None and len(strength) == len(downbeats) else [1.0] * len(downbeats)
    st = [min(1.0, max(0.3, float(s))) for s in st]
    idx, meter = _bars(out, downbeats, st, t, w)
    return {"version": VERSION, "beats": np.round(out, 4).tolist(), "bars": [round(float(out[i]), 4) for i in idx],
            "meter": meter, "fits": fits, "windows": win, "duration": round(dur, 3)}


def _state(x) -> int:
    """A window: 1 = the line holds here, -1 = it doesn't, 0 = nothing to judge by. Drums first; where they are missing or
    too loose to say (an orchestral song's drum stem is leakage), the neural beats."""
    c, off, coh, n, noff, ncoh = x
    if n >= 6 and coh >= OK_COH:
        return 1 if abs(off) <= 1000 * OK_OFF else -1
    if ncoh >= 0.9:
        return 1 if abs(noff) <= 25.0 else -1
    return -1 if n >= 12 and ncoh < 0.6 else 0


def steady(g: dict, a: float, b: float) -> bool:
    """Can a blend trust this grid over [a, b]? The music sits on it, or (a breakdown with nothing to judge by) the line
    carries straight on from music that does."""
    if a < -0.1 or b > g["duration"] + 0.5:
        return False
    st = [_state(x) for x in g["windows"] if a - 2 <= x[0] <= b + 2]
    if not st or st.count(-1) > 0.15 * len(st):
        return False
    if st.count(1) >= 0.5 * len(st):
        return True
    f = next((f for f in g["fits"] if f["start"] - 0.05 <= a and b <= f["end"] + 0.05), None)
    if f is None:
        return False
    near = [_state(x) for x in g["windows"] if f["start"] <= x[0] <= f["end"] and abs(x[0] - 0.5 * (a + b)) < 60]
    return near.count(1) >= 4 and near.count(-1) <= 0.15 * near.count(1)


def path_of(key: str) -> str:
    return os.path.join(HERE, "cache", "beatgrid", key + ".json")


def load(key: str) -> dict | None:
    """The song's grid from disk, or None."""
    if not ON:
        return None
    if key not in _G:
        try:
            g = json.load(open(path_of(key), encoding="utf-8"))
            _G[key] = g if g.get("version") == VERSION and not g.get("none") else None
        except (OSError, ValueError):
            return None
    return _G[key]


def hopeless(key: str) -> bool:
    """This version already tried and found too few beats: not worth another go at every start."""
    try:
        g = json.load(open(path_of(key), encoding="utf-8"))
        if not (g.get("none") and g.get("version") == VERSION):
            return False
        # tried before the song was fully processed (its drums or beats came later): worth another go
        at = os.path.getmtime(path_of(key))
        src = (os.path.join(HERE, "cache", "stems", key + "_drums.flac"), os.path.join(HERE, "cache", "ml", key + ".ml.json"))
        return not any(os.path.exists(p) and os.path.getmtime(p) > at for p in src)
    except (OSError, ValueError):
        return False


def make(key: str, song: str, beats, downbeats, strength=None, force: bool = False) -> dict | None:
    """load(), computing and storing it when it isn't there."""
    if not ON:
        return None
    g = None if force else load(key)
    if g is not None:
        return g
    if not force and hopeless(key):
        return None
    st = os.path.join(HERE, "cache", "stems", key + "_drums.flac")
    ml = os.path.join(HERE, "cache", "ml", key + ".ml.json")
    if os.path.exists(ml):                                       # the neural beats as they came, before any mixing
        try:
            d = json.load(open(ml, encoding="utf-8"))
            song = song or d.get("path") or ""
            if len(d.get("beats") or []) >= 16:
                beats, downbeats, strength = d["beats"], d.get("downbeats") or downbeats, None
        except (OSError, ValueError):
            pass
    if len(beats) < 16:                                          # the song's first analysis, then
        try:
            d = json.load(open(os.path.join(HERE, "cache", key + ".json"), encoding="utf-8"))
            if len(d.get("beats") or []) >= 16:
                beats, downbeats, strength = d["beats"], d.get("downbeats") or [], None
                song = song or d.get("path") or ""
        except (OSError, ValueError, AttributeError):
            pass
    if not os.path.exists(st):                                   # no drum stem: the song itself
        st = pathmap.local(song)
    if not st or not os.path.exists(st):
        return None
    g = compute(st, beats, downbeats, strength)
    none = g is None
    if none:
        g = {"version": VERSION, "none": True}
    os.makedirs(os.path.dirname(path_of(key)), exist_ok=True)
    tmp = path_of(key) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(g, fh)
    os.replace(tmp, path_of(key))
    _G[key] = None if none else g
    return _G[key]


def build(folder: str | None = None, force: bool = False, limit: int | None = None) -> dict:
    """Every processed song, or one folder's (song processing runs this after the stems are split)."""
    import glob
    import time
    if folder:
        from .analysis import cache_key
        from .library import scan
        jobs = [(cache_key(p), p) for p in scan(folder)]
    else:
        jobs = [(os.path.basename(f)[:-len(".ml.json")], "") for f in
                sorted(glob.glob(os.path.join(HERE, "cache", "ml", "*.ml.json")))]
    if not force:
        jobs = [j for j in jobs if load(j[0]) is None and not hopeless(j[0])]
    jobs = jobs[:limit]
    if os.environ.get("BEATGRID_SHARD"):                         # "0/4": several runs sharing one job list
        i, k = map(int, os.environ["BEATGRID_SHARD"].split("/"))
        jobs = jobs[i::k]
    t0, n = time.time(), 0
    for i, (key, song) in enumerate(jobs, 1):
        t1 = time.time()
        try:
            ok = make(key, song, [], [], force=force) is not None
            n += ok
            print(f"[{i}/{len(jobs)}] {time.time() - t1:4.1f}s {os.path.basename(song) or key}" if ok else
                  f"[{i}/{len(jobs)}] FAIL no beats or drums found: {os.path.basename(song) or key}", flush=True)
        except Exception as e:
            print(f"[{i}/{len(jobs)}] FAIL {os.path.basename(song) or key}: {e!r}"[:200], flush=True)
    return {"grids": n, "none": len(jobs) - n, "secs": round(time.time() - t0)}


if __name__ == "__main__":
    import sys
    av = sys.argv[1:]
    lim = int(av[av.index("--limit") + 1]) if "--limit" in av else None
    if lim is not None:
        del av[av.index("--limit"):av.index("--limit") + 2]
    print(json.dumps(build(next((a for a in av if not a.startswith("--")), None), force="--force" in av, limit=lim)))
