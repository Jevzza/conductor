"""What could be known at the decision (2026-12-27 user: "It shouldn't be getting any data that it doesn't know or wouldn't be able to
know in the moment"). CONDUCTOR_KNOWN=1: every teacher reads what usually follows a moment like this one instead of what really
followed. Off: nothing changes.

The game up to the decision stays as recorded. After it: DRAWS likely futures, each the real continuation of a moment in ANOTHER
recording (never one of the same date: recordings overlap; never a held-out one) that looked the same at its decision: enemies near
now and in the 4 s before, in a fight or not and for how long not, a boss, the hub, and the net's own forecast. Each is one whole
future: its enemies, its next clash, its major moments. The rule points are the mean over them (conductor_net.run), so a drop timed to
a clash earns as much as that clash was to be expected, and a long silence costs as much as enemies usually come back. The judge, and
the few things that need one strip, read the first. What holds the player lets go after one of the usual times, a different one per draw.
2026-12-27, 4,000 moments, likely against real: still fighting 20 s on 65 / 66 %, a clash within 12 s 20 / 19 %.

Still from the recording, on purpose: the user's own marks and the mission end (nn/mission_end.py). The marker's guesses are off.
nn/future_check.py tests all of this.
"""
from __future__ import annotations

import os
import re

import numpy as np

ON = os.environ.get("CONDUCTOR_KNOWN", "0") == "1"
DRAWS = 6
APART_S = 40.0                                               # two draws from one recording are at least this far apart
AFTER_S = 45.0                                               # a moment can lend its future when this much of it was recorded
POOL = 400
FADE_S = 4.0
KEPT = ("_crowd", "_fight", "_clash")                          # worked out from the strip: made again from the new one


def _dec() -> int:
    from .decisions import TICK
    return int(10.0 / TICK)                                  # conductor_net.DEC


def _day(m) -> str:
    rec = str(m.get("src", "")).split("@")[0]
    q = re.search(r"\d{4}-\d\d-\d\d", rec)
    return q[0] if q else rec


def _scale(m) -> float:
    from .feedback import _warp_of
    return float(_warp_of(m)[2])


# ── how a moment looks at its decision ───────────────────────────────────────
def looks(moms, Fo=None):
    """(what is there (n, 6), the forecast (n, k), has a forecast (n,)): the past and the forecast only"""
    from . import clash as CL, feedback as FB, fight as FT
    from .foresee import HOW, YES
    d, ny, nh = _dec(), len(YES), len(HOW)
    S, P, has = np.zeros((len(moms), 6), np.float32), np.zeros((len(moms), ny + nh), np.float32), np.zeros(len(moms), bool)
    for i, m in enumerate(moms):
        g = m["game"]
        past = dict(m, game=g[:d + 1])
        for k in KEPT:
            past.pop(k, None)
        ago = min(30.0, float(FT._strip(past)["ago"][d])) if FT.ON else 30.0
        S[i] = (np.sqrt(max(0.0, g[d, 10] * 30.0)), np.sqrt(max(0.0, g[d - 10:d, 10].mean() * 30.0)), ago <= FT.HOLD_S + 1e-6, np.log1p(ago),
                max(g[d, 3], g[d, 8]) > 0.5, FB.hub_calm(m))
        f = None if Fo is None else np.asarray(Fo[i], np.float32)
        if f is not None and f.ndim == 2:
            f = f[min(d, len(f) - 1)]
        if f is None or not np.any(f):
            continue
        p = np.clip(f[:ny], 0.01, 0.99)
        how = np.clip(f[ny:ny + nh], 0.0, None)
        how[[HOW.index(x) for x in ("crowd +2s", "crowd +5s", "crowd +10s")]] *= _scale(m)     # (a made-up copy's crowd is its own size)
        P[i], has[i] = np.concatenate([np.log(p / (1 - p)), np.sqrt(np.minimum(how, 2.0))]), True
    return S, P, has


class Likely:
    """The moments that can lend their future, and the search for those that looked like a given one."""

    def __init__(self, moms, Fo=None, hold=()):
        from . import clash as CL, feedback as FB, fight as FT
        S, P, has = looks(moms, Fo)
        ok = np.zeros(len(moms), bool)
        for i, m in enumerate(moms):
            rec = str(m.get("src", "")).split("@")[0]
            if m.get("aug") or "@" not in str(m.get("src", "")) or m.get("tg") is None or rec in hold or Fo is not None and not has[i]:
                continue
            if rec not in FB._FUT:
                FB._load_future(rec)
            ok[i] = (not CL.ON or CL.met(rec) is not None) and (not FT.ON or FT.held(m)[0] is None) and bool(FB._rec_at(rec, [float(m["tg"]) + AFTER_S])[2][0])
        self.m = [moms[i] for i in np.flatnonzero(ok)]
        if len(self.m) < 50 * DRAWS:
            raise RuntimeError(f"CONDUCTOR_KNOWN: only {len(self.m)} moments can lend their future")
        S, P = S[ok], P[ok]
        self.ws = np.array([1.5, 1.0, 1.5, 1.2, 2.0, 6.0], np.float32) / (S.std(0) + 1e-3)
        self.ws[5] = 6.0
        self.wp = np.where(np.arange(P.shape[1]) < P.shape[1] - 7, 0.5, 0.6).astype(np.float32) / (P.std(0) + 1e-3)
        self.S, self.P = S * self.ws, P * self.wp
        self.days = sorted({_day(m) for m in self.m})
        self.day = np.array([self.days.index(_day(m)) for m in self.m])
        self.rec = np.array([hash_(m["src"].split("@")[0]) for m in self.m])
        self.tg = np.array([float(m["tg"]) for m in self.m])

    def pick(self, moms, Fo=None, chunk: int = 1024) -> np.ndarray:
        """(n, DRAWS): which of self.m; the most alike first"""
        import torch
        S, P, has = looks(moms, Fo)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        s, p, day = torch.tensor(self.S, device=dev), torch.tensor(self.P, device=dev), torch.tensor(self.day, device=dev)
        s2, p2 = (s * s).sum(1), (p * p).sum(1)
        mine = np.array([self.days.index(_day(m)) if _day(m) in self.days else -1 for m in moms])
        out = np.zeros((len(moms), DRAWS), np.int64)
        for a in range(0, len(moms), chunk):
            x, y = (torch.tensor(v[a:a + chunk] * w, device=dev) for v, w in ((S, self.ws), (P, self.wp)))
            q = (x * x).sum(1)[:, None] + s2 - 2 * x @ s.T
            q = q + ((y * y).sum(1)[:, None] + p2 - 2 * y @ p.T) * torch.tensor(has[a:a + chunk], device=dev)[:, None]
            q = q.masked_fill(day[None] == torch.tensor(mine[a:a + chunk], device=dev)[:, None], float("inf"))
            v, o = q.topk(min(POOL, q.shape[1]), dim=1, largest=False)
            v, o = v.cpu().numpy(), o.cpu().numpy()
            for j in range(len(o)):
                got = []
                for apart in (APART_S, 0.0):                    # (0: too few in the pool)
                    for z, i in zip(v[j], o[j]):
                        if len(got) == DRAWS or not np.isfinite(z):
                            break
                        if i not in got and not any(self.rec[i] == self.rec[k] and abs(self.tg[i] - self.tg[k]) < apart for k in got):
                            got.append(int(i))
                if len(got) < DRAWS:
                    raise RuntimeError("CONDUCTOR_KNOWN: too few recordings of other dates")
                out[a + j] = got
        return out


def hash_(rec: str) -> int:
    import zlib
    return zlib.crc32(rec.encode())


_USUAL = None


def usual_left(held: float, k: int) -> float:
    """How much longer something still holds the player after `held` s: draw k of the recorded times that got this far (spread evenly
    from the short ones to the long ones)."""
    global _USUAL
    if _USUAL is None:
        import glob
        import pickle
        from .seam import HERE
        x = []
        for f in sorted(glob.glob(os.path.join(HERE, "cache", "nn", "fight", "*.jsonl.pkl"))):
            with open(f, "rb") as fh:
                x += [b - a for a, b in pickle.load(fh)[1]]
        _USUAL = np.sort(np.array(x, np.float64))
    left = _USUAL[_USUAL > held] - held
    return float(np.quantile(left, (k + 0.5) / DRAWS)) if len(left) >= 5 else 1.0


# ── the moment as the teachers read it ──────────────────────────────────────
def view(m: dict, others: list) -> dict:
    """others: the DRAWS moments whose futures it may have. Comes with the first; draw(v, k) gives the others."""
    from . import fight as FT
    if m.get("known"):
        return m
    out = {k: v for k, v in m.items() if k not in KEPT}
    if FT.ON:
        out["held_s"] = FT.held(m)[0]                           # how long so far; not until when
    out["met_past"] = _met(m, False)
    out["known"], out["others"] = True, others
    return draw(out, 0)


def draw(v: dict, k: int) -> dict:
    """The same moment with its k-th likely future."""
    from . import clash as CL
    from .decisions import TICK
    o, d = v["others"][k], _dec()
    out = {a: b for a, b in v.items() if a not in KEPT}
    g = out["game"] = np.array(v["game"], copy=True)
    g[d + 1:] = o["game"][d + 1:]
    # no change at the seam that neither game had: its own state until the other one's changes, and the difference in enemies fades
    for q in (slice(0, 5), slice(5, 10)):
        still = np.logical_and.accumulate((o["game"][d + 1:, q] == o["game"][d, q]).all(1))
        g[d + 1:, q][still] = v["game"][d, q]
    if len(g) > d + 1:
        fade = np.clip(1.0 - np.arange(1, len(g) - d) * TICK / FADE_S, 0.0, 1.0)
        g[d + 1:, 10] = np.maximum(0.0, g[d + 1:, 10] + fade * (v["game"][d, 10] - o["game"][d, 10]))
    out["T"] = o.get("T", v.get("T", len(g)))
    out["then"] = (o["src"].split("@")[0], float(o["tg"]))
    if v.get("held_s") is not None:
        out["usual_release"] = usual_left(float(v["held_s"]), k)
    if CL.ON:
        past, ahead = v["met_past"], _met(o, True)
        if past is not None:
            out["met"], out["met_ahead"] = np.concatenate([past, ahead]), True
    return out


def _met(m, ahead: bool):
    from . import clash as CL
    x = CL._own(m)[0] if CL.ON else None
    return None if x is None else x[x > 1e-6] if ahead else x[x <= 1e-6]


NO_LOAN: set = set()                                         # practice missions kept out of the lending too (views)


def keep_back(moms) -> set:
    """Recordings a run may hide to choose its weights (learn.hidden_missions): they lend nothing. Half as many again as it hides,
    in its own order; conductor_net.by_mission hides none but these."""
    from . import learn as LN
    if not LN.HIDE_M:
        return set()
    import collections
    import hashlib
    n = collections.Counter(m["src"].split("@")[0] for m in moms if not m.get("aug"))
    out, got = set(), 0
    for r in sorted(n, key=lambda t: hashlib.md5(("hide2" + t).encode()).hexdigest()):
        if got + n[r] <= 1.5 * LN.HIDE_M * sum(n.values()):
            out.add(r)
            got += n[r]
    return out


def views(moms, Fo=None, hold=()) -> list:
    NO_LOAN.clear()
    NO_LOAN.update(keep_back(moms))
    lk = Likely(moms, Fo, set(hold) | NO_LOAN)
    return [view(m, [lk.m[i] for i in r]) for m, r in zip(moms, lk.pick(moms, Fo))]
