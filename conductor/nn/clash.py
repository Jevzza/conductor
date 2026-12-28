"""The clash: the moment the player and a group really meet (2026-12-26 user, docs/goals.md "Listening round 1"): "The enemy hitting
you shouldn't be dictating the intensity"; the anticipation is there "so that the AI can learn when the most likely time is that
we're going to clash with the enemies, so that we can time the drop for that". CONDUCTOR_CLASH=1, on top of CONDUCTOR_REAL_FIGHT=1
(nn/fight.py, left as it is: its text is part of the key of the stored moves). Off: everything here IS fight.py's own.

  together   a kill with GROUP or more enemies within 10 m, or CLOSE or more within 10 m for CLOSE_S. Never the attack intensity,
             health, toughness, or player_locked_in_melee (which is the enemies' attacks as well: of its first moments after a quiet
             stretch only 1 in 7 has a kill or a group at hand within 2 s). Kills alone won't do: they are the whole team's.
  a clash    the first of these after QUIET_S without any.
  engaged    together within the last fight.HOLD_S.

The net's inputs ("since the last blow" and the felt crowd) read the past only, by the same Meet() live and in training. The
teachers also know the next clash from the recording. The moves on offer are drawn as before (listing()): no stored render is lost.
"""
from __future__ import annotations

import contextlib
import os
import pickle

import numpy as np

from . import fight as FT

ON = FT.ON and os.environ.get("CONDUCTOR_CLASH", "0") == "1"
GROUP, CLOSE, CLOSE_S, QUIET_S = 3.0, 5.0, 0.6, 8.0
STEP = 0.2                                                   # moments.STEP: the live director looks as often
AHEAD_S = 12.0                                               # a clash this near asks for its drop
LEAVE_S = 5.0                                                # further off than this, holding medium is right too: there is time
LATE_S, EARLY_S = 8.0, 2.0                                   # past half a bar, what the drop earns is gone after this
NONE = 999.0

FLAGS = FT.FLAGS + (("clash_in", "clash_ago") if ON else ())        # teachers only, s
KIND = ("end_s", "drop_s", "led", "low_s") if ON else FT.KIND       # per move: its drop is heard after; a build leads into it
_COL = "foe_10"


# ── from the telemetry ───────────────────────────────────────────────────
class Meet:
    """One look at the game after the other -> are they together now. Keeps what it needs; knows no future."""

    def __init__(self):
        self.kills = self.close = None

    def add(self, t: float, foe10: float, kills: float) -> bool:
        killed = self.kills is not None and kills > self.kills + 1e-6 and foe10 >= GROUP
        self.kills = kills
        if foe10 < CLOSE:
            self.close = None
        elif self.close is None:
            self.close = t
        return bool(killed or self.close is not None and t - self.close >= CLOSE_S - 1e-6)


def meets(ts, foe10, kills) -> np.ndarray:
    """the times at which they are together"""
    m = Meet()
    return np.array([t for t, f, k in zip(ts, foe10, kills) if m.add(float(t), float(f), float(k))], np.float64)


def clashes(met) -> np.ndarray:
    met = np.asarray(met, np.float64)
    return met[np.r_[True, np.diff(met) > QUIET_S]] if len(met) else met


_MET: dict = {}


def met(rec: str):
    """meets() of a whole recording (kept on disk), or None when it has no such numbers"""
    if rec in _MET:
        return _MET[rec]
    from .seam import HERE
    p, out = os.path.join(HERE, "recordings", rec), None
    if os.path.exists(p):
        f = os.path.join(HERE, "cache", "nn", "fight", rec + ".met.pkl")
        stamp = (1, GROUP, CLOSE, CLOSE_S, os.path.getsize(p), os.path.getmtime(p))
        if os.path.exists(f):
            with open(f, "rb") as fh:
                was, out = pickle.load(fh)
            if was == stamp:
                _MET[rec] = out
                return out
        from .. import moments as MO
        v = {_COL: [], "kills_5s": []}
        for t, e in MO._events(p):
            if e.kind == "param" and e.data.get("name") in v:
                v[e.data["name"]].append((float(t), float(e.data.get("value") or 0.0)))
        out = None
        if v[_COL]:
            ts = np.arange(v[_COL][0][0], max(x[-1][0] for x in v.values() if x) + 10.0, STEP)
            s = {}
            for k, x in v.items():
                x = np.array([(-1e9, 0.0)] + sorted(x))
                s[k] = x[np.searchsorted(x[:, 0], ts, side="right") - 1, 1]
            out = meets(ts, s[_COL], s["kills_5s"])
        os.makedirs(os.path.dirname(f), exist_ok=True)
        tmp = f"{f}.{os.getpid()}"
        with open(tmp, "wb") as fh:
            pickle.dump((stamp, out), fh)
        os.replace(tmp, f)
    _MET[rec] = out
    return out


def since(t, met_) -> np.ndarray:
    """s since they were last together, at each time; 1e9 before the first"""
    t = np.asarray(t, np.float64)
    if met_ is None or not len(met_):
        return np.full(t.shape, 1e9)
    i = np.searchsorted(met_, t + 1e-6, side="right") - 1
    return np.where(i >= 0, np.maximum(0.0, t - met_[np.maximum(i, 0)]), 1e9)


def engaged_at(rec: str, t) -> np.ndarray:
    return since(t, met(rec)) <= FT.HOLD_S + 1e-6


# ── one moment ───────────────────────────────────────────────────────────
def _own(m):
    """(when they were together in s from the decision, or None: not known; does it know the future). m["met"]: the live
    director's own list, or a made-up moment's; else the recording, through a made-up copy's time warp."""
    if "met" in m:
        return np.asarray(m["met"], np.float64), bool(m.get("met_ahead"))
    src = str(m.get("src", ""))
    if "@" not in src or m.get("tg") is None:
        return None, False
    x = met(src.split("@")[0])
    if x is None:
        return None, False
    from .decisions import TICK
    from .feedback import _warp_of
    r, sh, _ = _warp_of(m)
    return (x - (float(m["tg"]) - sh * TICK)) * r, True


_OLD, _LISTING = FT._strip, False


def _strip(m) -> dict:
    """fight._strip, the fight by who is together instead of who attacks"""
    if _LISTING:
        return _OLD(m)
    s, g = m.get("_clash"), m["game"]
    if s is None or s["of"] is not g:
        from .decisions import TICK
        t = np.arange(len(g)) * TICK - FT._d() * TICK
        boss = (g[:, 3] > 0.5) | (g[:, 8] > 0.5)
        x, _ = _own(m)
        if x is None:                                        # a rated clip or an old recording: only its own strip is known
            b = np.zeros(len(g), bool)
            b[1:] = (np.diff(g[:, 12]) > 1e-6) & (g[1:, 10] * 30.0 >= FT.NEAR)
            ago = FT.since(t, b)
        else:
            ago = since(t, x)
        s = m["_clash"] = {"of": g, "ago": ago, "eng": ago <= FT.HOLD_S + 1e-6, "boss": boss}
        s["near"] = FT.cap(g[:, 10] * 30.0, s["eng"], boss)
    return s


if ON:
    FT._strip = _strip                                       # near / cols / flags / selftrain.crowd_curve all read it


@contextlib.contextmanager
def listing(m):
    """While the list of moves is made: the moment as it was read before the switch, so the list is the stored one"""
    global _LISTING
    if not ON or _LISTING:
        yield
        return
    keep, _LISTING = m.pop("_crowd", None), True
    try:
        yield
    finally:
        _LISTING = False
        m.pop("_crowd", None)
        m.pop("_fight", None)
        if keep is not None:
            m["_crowd"] = keep


@contextlib.contextmanager
def picking(kept: list):
    """While a round's practice moments are picked: read as before the switch too, or a few others are picked and none of the
    stored sounds fit (2026-12-26: 8 of 27,205 differed, and all of them were rendered again). kept: gets the moments."""
    global _LISTING
    was, _LISTING = _LISTING, True
    try:
        yield
    finally:
        _LISTING = was
        if ON:
            for m in kept:
                m.pop("_crowd", None)
                m.pop("_fight", None)


def flags(m) -> list:
    out = FT.flags(m)
    if not ON:
        return out
    x, ahead = _own(m)
    c = clashes(x) if x is not None else np.zeros(0)
    nxt, was = c[c > 1e-6], c[c <= 1e-6]
    in_s, ago = float(nxt[0]) if ahead and len(nxt) else NONE, float(-was[-1]) if len(was) else NONE
    from . import conductor_net as CN
    out[FT.FLAGS.index("contact")] = float(ago <= FT.CONTACT_S and not CN.boss_now(m))
    return out + [min(NONE, in_s), min(NONE, ago)]


def moves(m, c) -> list:
    """(s until this move's drop: an intense part, horde or peak, begins in what then plays, 0 when it is playing; does a build
    lead into it). A move that leaves the song's position alone: the song's own next one. An insert: its own start."""
    from . import conductor_net as CN, gpu_routes as GR
    S, big = GR.struct(), ("horde", "peak")
    moved = c is not None and not c[0].endswith("stays)") and c[6] not in ("keep", "layer", "stem remix", "insert") and len(c[1]) > len(m["pre"])
    key, t, lead = m["key"], float(m["pdec"]), 0.0
    rate = float(m["cur"].get("rate", 1.0) or 1.0)
    if moved:
        land = next((s for s in reversed(c[1][len(m["pre"]):]) if s.get("t1", 1e9) >= 1e3), None)
        if land is None:
            return [NONE, 0.0]
        key, rate = land["key"], float(land.get("rate", 1.0) or 1.0)
        t, lead = float(land["at"]) + (float(c[4]) - float(land["t0"])) * rate + 0.05, float(c[4]) - CN.DEC
    st = S.get(key)
    if st is None:
        return [NONE, 0.0]
    role = GR.role_at(st, t)
    if role in big:
        return [max(0.0, lead), float(moved and "build" in c[6])]
    for s0, _, r_, _ in st["sec"]:
        if s0 > t and r_ in big:
            d = lead + (float(s0) - t) / rate
            return [d if d <= 30.0 else NONE, float(GR.role_at(st, float(s0) - 0.3) == "build")]
    return [NONE, 0.0]


# ── the points ───────────────────────────────────────────────────────────
def worth(e, half, led):
    """what a drop e s after (-: before) the clash is worth: 1 within half a bar of it, a little less without a build into it"""
    on = np.abs(e) <= half
    late = 0.6 * np.clip(1.0 - (e - half) / LATE_S, 0.0, 1.0)
    early = 0.7 * np.clip(1.0 + (e + half) / EARLY_S, 0.0, 1.0)
    return np.where(on, np.where(led, 1.0, 0.85), np.where(e > 0, late, early))


def view(v, f, T, n: int) -> None:
    FT.view(v, f, T, n)
    if not ON:
        return
    v.drop_s, v.led, v.low_s = T[..., n + 1], T[..., n + 2] > 0.5, T[..., n + 3]
    v.clash_in, v.clash_ago = f["clash_in"], f["clash_ago"]
    half = getattr(v, "bar_l", v.bar_s) / 2.0
    now = v.contact & (v.clash_in > AHEAD_S)
    at = np.where(now, -v.clash_ago, v.clash_in)
    v.clash = (now | (v.clash_in <= AHEAD_S)) & (v.now < 4) & ~v.boss & ~v.held_now & ~v.hub
    x, hot = v.drop_s - at, v.ins_hot | v.lk["big hit"]                             # (a short insert or a hit is a small drop)
    v.on_clash = v.clash * np.where(hot, 0.6 * worth(v.heard_in - at, half, True),
                                    (v.music | v.keep) * (v.drop_s < NONE) * worth(x, half, v.led))
    # the intensity before anybody meets: from a bar or so too soon on, all of it five seconds too soon
    v.too_soon = v.clash * np.where(hot, 1.0, v.music) * np.clip((at - half - EARLY_S - np.where(hot, v.heard_in, v.drop_s)) / 3.0, 0.0, 1.0)
    v.times_it = v.on_clash >= 0.5
    v.free = 1.0 - np.minimum(1.0, v.on_clash / 0.4)                                # how much of the other points' losses it still takes
    v.clash_on = v.clash & v.times_it.any(1, keepdims=True)                         # something on offer (or the song itself) can do it
    v.reason, v.int_reason = v.reason | (v.times_it & v.music).any(1, keepdims=True), v.int_reason | v.times_it


_NO_EXCUSE = ("moves and ducks follow the bar", "another song only when this one has nothing that fits, or is due", "the next song is introduced",
              "a song that has just begun loops", "no layer on top of the last one", "the whole playlist gets played", "no blend without bass")


def wrap(nm: str, fn):
    """A move whose drop lands on the clash is not marked down for being early, needless or not calm (how it sounds and which
    song it takes still count)"""
    g = FT.wrap(nm, fn)
    if not ON or nm.startswith(_NO_EXCUSE):
        return g

    def one(v):
        when, win, lose = g(v)
        return when, win, lose * v.free
    return one


def _clash(v):
    wait = v.keep & (v.clash_in <= AHEAD_S) & (v.clash_in > LEAVE_S)
    after = v.contact & (v.clash_in > AHEAD_S)
    return v.clash_on, np.maximum(v.on_clash, 0.3 * wait), np.maximum(v.too_soon, after & (v.music & (v.drop_s >= NONE) | v.rest))


def _wait(v):
    when, win, lose = FT._wait(v)
    return when & ~v.clash_on, win, lose * v.free


NAME = "the drop lands on the clash"
POINTS = [p for p in FT.POINTS if p[2] is not FT._contact]
POINTS = [(nm, why, _wait if fn is FT._wait else fn, w, l) for nm, why, fn, w, l in POINTS] + [
    (NAME, "2026-12-26 user: 'learn when the most likely time is that we're going to clash with the enemies, so that we can time the drop for "
     "that'; 'the enemy hitting you shouldn't be dictating the intensity'", _clash, 3.0, 3.0)] if ON else FT.POINTS
