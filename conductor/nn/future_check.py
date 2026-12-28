"""Does any lesson use the future? (2026-12-27 user: never teach what the net can't know.) Everything the game does after the decision is
swapped for something else and the lessons are made again: they must come out the same.

  python -m conductor.nn.future_check [moments.pkl] [--n 400]      exit 0: none does; 2: some do (named, with the share changed)

Checked: every flag the rule points read (feedback.flags), the intensity teacher, "does the game call for a move", which decisions are
drawn more often, and the strip the judge and the crowd rules read. NOT checked here: the user's marks, the mission end, the made-up
silence guesses (mark_reward), and anything that goes past known.view().
"""
from __future__ import annotations

import os
import pickle
import random
import sys

import numpy as np


def lessons(m, fo, lk=None) -> dict:
    """lk: known.Likely, when the switch is on: the lessons of every likely future"""
    from . import known as KN
    if not KN.ON:
        return _lessons({k: x for k, x in m.items() if k not in KN.KEPT})
    v = KN.view(m, [lk.m[i] for i in lk.pick([m], [fo])[0]])
    return {f"{k}, draw {i}" if i else k: x for i in range(KN.DRAWS) for k, x in _lessons(KN.draw(v, i)).items()}


def _lessons(v) -> dict:
    from . import conductor_net as CN, feedback as FB, fight as FT, known as KN, selftrain as ST
    from .decisions import TICK
    d, f = KN._dec(), FB.flags(v)
    names = list(FB.FLAGS) + [f"flag {i}" for i in range(len(FB.FLAGS), len(f))]
    tail = list(getattr(FB, "FLAGS_R", ())) * FB.REST_SPAN + list(getattr(FB, "FLAGS_L", ())) * bool(FB.LOOP) + list(FB.FLAGS_A) * bool(FB.P24)
    if tail:
        names[len(f) - len(tail):] = tail
    if FT.ON:
        from . import clash as CL
        k = len(f) - len(tail) - len(CL.FLAGS)
        names[k:k + len(CL.FLAGS)] = list(CL.FLAGS)
    out = dict(zip(names, (float(x) for x in f)))
    out["intensity teacher"], out["the game calls for a move"] = ST.game_level(v), float(CN.move_belongs(v))
    w = FT.near(v)[d:d + int(8.0 / TICK) + 1]
    out["crowd in the 8 s of a DJ move"] = float(w.max()) if len(w) else 0.0
    out["how long it still holds the player"] = float(v.get("usual_release") or 0.0) if KN.ON else FT.held(v)[1]
    out["the judge's strip"] = float(np.abs(v["game"] * np.arange(1, v["game"].shape[1] + 1)).sum())
    if FB.LOOP:
        out["drawn more often: loop"] = float(FB.loop_fits_near(v))
    return out


class other_future:
    """The recordings with another future after game time tg (kind 0: nobody comes; 1: a crowd, a boss, a clash at once)."""

    def __init__(self, m, kind):
        self.m, self.kind = m, kind

    def __enter__(self):
        from . import clash as CL, feedback as FB, fight as FT
        rec, tg = self.m["src"].split("@")[0], float(self.m.get("tg", 0.0) or 0.0)
        if rec not in FB._FUT:
            FB._load_future(rec)
        self.rec, self.was = rec, (FB._FUT[rec], CL.met(rec), FT.spans(rec))
        f, met, sp = self.was
        st = []
        for t, near, boss in f["st"]:
            a, near, boss = t > tg + 1e-6, near.copy(), boss.copy()
            near[a], boss[a] = (0.0, False) if self.kind == 0 else (30.0, True)
            st.append((t, near, boss))
        eng = [np.where(x[0] > tg + 1e-6, bool(self.kind), e) for x, e in zip(f["st"], f.get("eng") or [])]
        FB._FUT[rec] = dict(f, st=st, major=np.concatenate([f["major"][f["major"] <= tg], [tg + 3.0] * self.kind]), **({"eng": eng} if eng else {}))
        if met is not None:
            CL._MET[rec] = np.concatenate([met[met <= tg], tg + 4.0 + np.arange(0, 20 * self.kind, 0.5)])
        FT._SPANS[rec] = [(a, b if b <= tg else tg + (0.4 if self.kind else 60.0)) for a, b in sp if a <= tg]
        m = {k: v for k, v in self.m.items() if k not in ("_crowd", "_fight", "_clash")}
        from .known import _dec
        g, d = m["game"].copy(), _dec()
        g[d + 1:] = 0.0
        g[d + 1:, 8 if self.kind else 5] = 1.0
        g[d + 1:, 10], g[d + 1:, 13] = (1.0, 1.0) if self.kind else (0.0, 0.0)
        g[d + 1:, 12] = g[d, 12] + np.arange(len(g) - d - 1) * 0.2 * self.kind
        m["game"] = g
        return m

    def __exit__(self, *a):
        from . import clash as CL, feedback as FB, fight as FT
        FB._FUT[self.rec], CL._MET[self.rec], FT._SPANS[self.rec] = self.was


def check(moms, n: int = 400, fo=None, seed: int = 0) -> dict:
    """{lesson: share of decisions where another future changes it}, only those that change; "decisions": how many were looked at."""
    pick = [i for i, m in enumerate(moms) if "@" in str(m.get("src", "")) and m.get("tg") is not None]
    pick = random.Random(seed).sample(pick, min(n, len(pick)))
    bad = {}
    from . import known as KN
    lk = KN.Likely(moms, fo) if KN.ON else None
    for i in pick:
        m, f = moms[i], None if fo is None else fo[i]
        was, diff = lessons(m, f, lk), set()
        for kind in (0, 1):
            with other_future(m, kind) as m2:
                now = lessons(m2, f, lk)
            diff |= {k for k in was if abs(was[k] - now[k]) > 1e-5}
        for k in {k.split(", draw ")[0] for k in diff}:
            bad[k] = bad.get(k, 0) + 1
    return {"decisions": len(pick), "use the future": {k: round(v / max(1, len(pick)), 4) for k, v in sorted(bad.items(), key=lambda x: -x[1])}}


def main(a) -> int:
    from .seam import HERE
    n = int(a[a.index("--n") + 1]) if "--n" in a else 400
    p = next((x for x in a if x.endswith(".pkl")), None)
    if p is None:
        import glob
        p = max(glob.glob(os.path.join(HERE, "cache", "nn", "rounds", "pass*", "r*", "moments.pkl")), key=os.path.getmtime)
    with open(p, "rb") as fh:
        moms = pickle.load(fh)
    rng = np.random.default_rng(0)
    from . import foresee as FS, known as KN
    fo = [np.concatenate([rng.uniform(0, 1, len(FS.YES)), rng.uniform(0, 1, FS.NOUT - len(FS.YES))]).astype(np.float32) for _ in moms]    # any forecast will do: it is held fixed
    r = check(moms, n, fo)
    print(f"future_check: {r['decisions']} decisions from {os.path.basename(os.path.dirname(os.path.dirname(p)))}, CONDUCTOR_KNOWN={int(KN.ON)}")
    if not r["decisions"]:
        print("nothing to check")
        return 3
    for k, v in r["use the future"].items():
        print(f"  USES THE FUTURE  {k}: {v:.1%} of decisions")
    print("  PASS: no checked lesson uses the future" if not r["use the future"] else "  FAIL")
    return 2 if r["use the future"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
