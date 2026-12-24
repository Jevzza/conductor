"""The end of a won mission, as something the Conductor net learns (2026-12-18).

2026-12-18 user: at the end of a successful mission the game plays a short victory cutscene, then the results screen.
Conductor keeps playing through the cutscene, BUILDING, with a DROP landing exactly when the results screen appears; the
intense part plays on under the results screen, then it eases out to calm. Learned, not a rule.

In the recordings: music_game_state goes mission -> victory (t_v); 3-10 s later (mostly 6-8) back to mission and then
game_score_win = the results screen (t_r); 20-75 s after that, loading (t_out). Defeat is not part of this.

2026-12-23 user: no calm "hold music" under the results screen. With CONDUCTOR_END_STAY=1 (training) the intense part stays
up until that screen closes: calm or silence anywhere from victory to t_out loses, nothing rewards calm.

Everything here is off unless CONDUCTOR_MISSION_END=1 (training, and the live app only with a net trained with it):
  * moments._missions: a mission stretch that ends in a victory runs on through the cutscene and the results screen
    (to loading, at most RESULTS_S after t_r, + TAIL_S of game strip after the last decision);
  * the net gets NF more inputs per tick (past only, like the game): in the victory cutscene, on the results screen,
    time since victory (x 1/60 s). A net started from one without them gets zero weights there (CONDUCTOR_INIT);
  * targets: synthetic marks at exact times on every mission end - a build arriving at t_r, a drop at t_r, calm
    14-26 s into the results screen; a song change or silence inside the cutscene loses, calm before t_r + 12 loses.
    They count like the user's marks (nn/mark_reward.kinds_of: the same reading of the net's moves), weight
    CONDUCTOR_W_END; the crowd level the other teachers read (selftrain.crowd_curve) follows the same shape there;
  * 1 in UNSEEN_EVERY mission ends (fixed by a hash of recording + time) is never trained on: `check` counts on them.

    python -m conductor.nn.mission_end table                  every mission end found, train / unseen, render commands
    python -m conductor.nn.mission_end check <snippet.json>   did a live-path render do it (net_director snippet)
"""
from __future__ import annotations

import json
import os
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ON = os.environ.get("CONDUCTOR_MISSION_END", "0") == "1"
STAY = os.environ.get("CONDUCTOR_END_STAY", "0") == "1"             # 2026-12-23: intense until the results screen closes
W_END = float(os.environ.get("CONDUCTOR_W_END", "3.0"))            # the move that does it, at the right time
W_MISS = float(os.environ.get("CONDUCTOR_W_END_MISS", "1.5"))      # a song change / calm / silence where it doesn't belong
W_SKIP = float(os.environ.get("CONDUCTOR_W_END_SKIP", "2.0"))      # nothing done although the build / drop / calm could be met now
UNSEEN_EVERY = int(os.environ.get("CONDUCTOR_END_UNSEEN", "5"))   # 1 in 5 mission ends kept unseen (0 = none)
NF = 3                                                             # net inputs: cutscene, results screen, time since victory
RESULTS_S = 60.0                                                   # the results stretch used: to loading, at most this long
TAIL_S = 20.0                                                      # game strip after the last decision (moments.POST_S)
SINCE_S = 60.0
CUT_MIN, CUT_MAX = 2.0, 15.0                                       # victory -> results screen, s (anything else is not one)
TOL = 2.0                                                          # s: build / drop on the results screen
CALM = (14.0, 26.0)                                                # s after t_r: where the ease to calm lands
CALM_EARLY = 12.0                                                  # calm before t_r + this kills the drop
QUIET = 25.0                                                       # no silence from t_v to t_r + this
CACHE = os.path.join(HERE, "cache", "nn", "mission_ends.json")
VERSION = 2


# ── where the mission ends are ─────────────────────────────────────────────────────────────────────────────
def ends(ev) -> list:
    """[{"t_v", "t_r", "t_out"}] of one recording's events (moments._events): every won mission's victory cutscene
    (t_v .. t_r) and results screen (t_r .. t_out)."""
    st = [(t, e.data.get("value")) for t, e in ev if e.kind == "state" and e.data.get("group") == "music_game_state"]
    out = []
    for i in range(1, len(st)):
        if st[i][1] != "victory" or st[i - 1][1] != "mission":
            continue
        t_v = st[i][0]
        nxt = [(t, v) for t, v in st[i + 1:] if v != "victory"]
        if not nxt:
            continue
        t_r = nxt[0][0]
        if not CUT_MIN <= t_r - t_v <= CUT_MAX or nxt[0][1] not in ("mission", "game_score_win"):
            continue
        t_out = next((t for t, v in nxt if v not in ("mission", "game_score_win", "victory")), None)
        t_out = min(t_out if t_out is not None else ev[-1][0], t_r + RESULTS_S)
        out.append({"t_v": float(t_v), "t_r": float(t_r), "t_out": float(t_out)})
    return out


def extend(spans, ev) -> list:
    """moments._missions with each stretch that ends in a victory run on through the cutscene and the results screen.
    The same stretches, in the same order (marks and rollouts number them), only some end later."""
    es = {round(e["t_v"], 3): e for e in ends(ev)}
    last = ev[-1][0] if ev else 0.0
    out = []
    for k, (a, b) in enumerate(spans):
        e = es.get(round(b, 3))
        if e is not None:
            nxt = spans[k + 1][0] if k + 1 < len(spans) else last
            b = max(b, min(e["t_out"] + TAIL_S, nxt, last))
        out.append((a, b))
    return out


def unseen(rec: str, t_v: float) -> bool:
    """Kept out of training, for checking (fixed per mission end, whatever else changes). By the game clock only, so
    copies of one recording (several files hold the same missions) keep the same mission end unseen in all of them."""
    return UNSEEN_EVERY > 0 and zlib.crc32(f"victory@{int(round(t_v))}".encode()) % UNSEEN_EVERY == 0


def table(names=None) -> dict:
    """{recording file name: [{"mission", "t_v", "t_r", "t_out", "unseen"}]}, cached (cache/nn/mission_ends.json)."""
    import glob
    files = sorted(glob.glob(os.path.join(HERE, "recordings", "darktide_*.jsonl")))
    if names is not None:
        files = [f for f in files if os.path.basename(f) in names]
    try:
        cache = json.load(open(CACHE, encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    if cache.get("version") != VERSION:
        cache = {"version": VERSION}
    out, dirty = {}, False
    for f in files:
        n, stamp = os.path.basename(f), [os.path.getsize(f), os.path.getmtime(f)]
        c = cache.get(n)
        if c is None or c["stamp"] != stamp:
            from .. import moments as M
            ev = M._events(f)
            spans = M._missions(ev, end=False)
            es = []
            for e in ends(ev):
                k = next((k for k, (a, b) in enumerate(spans) if abs(b - e["t_v"]) < 1e-3), None)
                if k is not None:                    # (a last stretch under 5 min after a mid-mission cutscene: not trained)
                    es.append(dict(e, mission=k, unseen=unseen(n, e["t_v"])))
            c = cache[n] = {"stamp": stamp, "ends": es}
            dirty = True
        if c["ends"]:
            out[n] = c["ends"]
    if dirty:
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        json.dump(cache, open(CACHE + ".tmp", "w", encoding="utf-8"), indent=1)
        os.replace(CACHE + ".tmp", CACHE)
    return out


def end_of(tab: dict, m: dict):
    """The mission end a moment (conductor_net moment: src "recording@t", tg) is inside, or None."""
    rec = m["src"].split("@")[0]
    tg = float(m.get("tg", m["src"].split("@")[1].split(" ")[0]))
    return next((e for e in tab.get(rec, ()) if e["t_v"] <= tg + 1e-6 and tg - _dec() < e["t_out"]), None)


def _dec():
    from .conductor_net import DEC
    return DEC


# ── the net's inputs ───────────────────────────────────────────────────────────────────────────────────────
def feats(tg: float, t_v, t_r=None, t_out=None, T: int = 96, tick: float = 0.4, dec: float = 10.0) -> np.ndarray:
    """(T, NF) per tick of a strip whose decision (game time tg) sits at dec: in the victory cutscene, on the results
    screen, time since victory / SINCE_S. Past only (ticks after the decision are 0), as the game columns. Live: t_r /
    t_out None until they happen."""
    out = np.zeros((T, NF), np.float32)
    if t_v is None:
        return out
    t = tg - dec + np.arange(T) * tick
    t_r = np.inf if t_r is None else t_r
    t_out = np.inf if t_out is None else t_out
    past = np.arange(T) <= int(round(dec / tick))
    after = (t >= t_v) & (t < t_out) & past
    out[:, 0] = after & (t < t_r)
    out[:, 1] = after & (t >= t_r)
    out[:, 2] = np.clip((t - t_v) / SINCE_S, 0.0, 1.0) * after
    return out


def level(m: dict, e: dict, base: np.ndarray, tick: float = 0.4, dec: float = 10.0) -> np.ndarray:
    """The crowd level (0-4, selftrain.crowd_curve) the teachers read at a mission end: building through the cutscene
    (1.5 -> 2.5), full (3) for 15 s of the results screen, easing to 0 by t_r + 25. Before victory: the game's own."""
    tg = float(m.get("tg", 0.0))
    t = tg - dec + np.arange(len(base)) * tick
    tv, tr = e["t_v"], e["t_r"]
    lv = np.where(t < tr, 1.5 + (t - tv) / max(1e-3, tr - tv),
                  np.where(t < tr + 15.0, 3.0, np.clip(3.0 * (1.0 - (t - tr - 15.0) / 10.0), 0.0, 3.0)))
    if STAY:
        lv = np.where(t < tr, lv, 3.0)
    out = np.where(t >= tv, lv, base).astype(np.float32)
    out[t >= e["t_out"]] = 0.0
    return out


# ── the targets: synthetic marks ───────────────────────────────────────────────────────────────────────────
def score(moments: list, cands: list, Tb, dec: float, tab: dict):
    """(len(moments), moves) to add to the teachers' scores, and a count of what was judged (as mark_reward.score).
    Judged: decisions from victory to t_r + CALM[1] of every mission end that is not kept unseen."""
    from .mark_reward import kinds_of
    A = Tb.shape[1]
    S = np.zeros((len(moments), A), np.float32)
    n = {"mission ends": int(sum(len(v) for v in tab.values())),
         "unseen (never trained on)": int(sum(e["unseen"] for v in tab.values() for e in v)),
         "decisions judged": 0, "with a winning move in reach": 0}
    for i, m in enumerate(moments):
        if m.get("aug"):
            continue
        e = end_of(tab, m)
        if e is None or e["unseen"]:
            continue
        tg = float(m.get("tg", m["src"].split("@")[1]))
        tv, tr = e["t_v"], e["t_r"]
        if tg > (e["t_out"] if STAY else min(e["t_out"], tr + CALM[1])):
            continue
        n["decisions judged"] += 1
        reach = False
        for j, c in enumerate(cands[i][:A]):
            best, worst = 0.0, 0.0
            for k, arr in kinds_of(c, Tb[i, j], dec):
                g = tg + (arr - dec)
                if k in ("build", "drop"):
                    d = abs(g - tr)
                    if d <= TOL:
                        best = max(best, W_END * (1.0 - 0.5 * d / TOL))
                elif k == "calm" and STAY:
                    if tv <= g < e["t_out"]:
                        worst = min(worst, -W_MISS)
                elif k == "calm":
                    if tr + CALM[0] <= g <= tr + CALM[1]:
                        mid = (CALM[0] + CALM[1]) / 2
                        best = max(best, W_END * (1.0 - 0.5 * abs(g - tr - mid) / (mid - CALM[0])))
                    elif tv <= g < tr + CALM_EARLY:
                        worst = min(worst, -W_MISS)
                elif k == "song":
                    if tv <= g < tr - TOL:
                        worst = min(worst, -W_MISS)
                elif k == "nothing":
                    if tv <= g <= (e["t_out"] if STAY else tr + QUIET):
                        worst = min(worst, -W_END)
            S[i, j] = best if best > 0 else worst
            reach = reach or best > 0
        if reach:
            n["with a winning move in reach"] += 1
            S[i, 0] = -W_SKIP
    return S, n


# ── the live director ──────────────────────────────────────────────────────────────────────────────────────
class Live:
    """t_v / t_r as the live game shows them (music_game_state), for NetDirector. Reset when the mission is left."""
    def __init__(self):
        self.t_v = self.t_r = None
        self._prev = None

    def see(self, st, now: float, playing: bool):
        if st == "victory" and self._prev == "mission" and playing and self.t_v is None:
            self.t_v = now
        elif self.t_v is not None and self.t_r is None and st != "victory":
            self.t_r = now
        self._prev = st

    def reset(self):
        self.t_v = self.t_r = None

    def through(self, st) -> bool:
        """Is this the end of a mission the net plays on through (cutscene, results screen)?"""
        return self.t_v is not None and st in ("victory", "mission", "game_score_win")

    def strip(self, now: float, T: int, tick: float, dec: float) -> np.ndarray:
        return feats(now, self.t_v, self.t_r, None, T, tick, dec)


# ── checking a live-path render ────────────────────────────────────────────────────────────────────────────
def check(path: str) -> dict:
    """Did a live-path render (net_director snippet, CONDUCTOR_MISSION_END=1) build through the cutscene, drop on the
    results screen and ease out? One row per mission end inside the render; unseen ones are the ones that count."""
    from .. import moments as M
    from . import mark_check as MC
    d = json.load(open(path, encoding="utf-8"))
    import glob                                               # the render names its recording as snippet was given it
    rec = os.path.basename(next(f for f in sorted(glob.glob(os.path.join(HERE, "recordings", "darktide_*.jsonl")))
                                if d["recording"] in os.path.basename(f)))
    es = [e for e in table({rec}).get(rec, []) if e["mission"] == int(d["mission"])]
    ev = M._events(os.path.join(HERE, "recordings", rec))
    span = [s for s in M._missions(ev, end=False) if s[1] - s[0] > 120][int(d["mission"])]
    t0 = span[0] + float(d.get("t0") or 0.0)
    mv = MC.moves(d)
    by = {k: np.array([a for kk, a in mv if kk == k]) for k in ("hit", "drop", "calm", "build", "song", "silent")}
    near = lambda k, t, tol: bool(len(by[k]) and np.min(np.abs(by[k] - t)) <= tol)
    inside = lambda k, a, b: int(((by[k] >= a) & (by[k] <= b)).sum()) if len(by[k]) else 0
    tl = np.array(d.get("timeline") or [[0, 0, 0, 1, 1, 0]], np.float64)
    rows = []
    for e in es:
        tv, tr = e["t_v"] - t0, e["t_r"] - t0
        if not len(tl) or tl[-1, 0] < tr + CALM[1]:
            rows.append({"t_v": round(tv, 1), "t_r": round(tr, 1), "unseen": e["unseen"], "note": "render ends before t_r + 26 s"})
            continue
        rows.append({"t_v": round(tv, 1), "t_r": round(tr, 1), "unseen": e["unseen"],
                     "build arrives on the results screen": near("build", tr, TOL),
                     "drop on the results screen": near("drop", tr, TOL),
                     **({"calm moves before the results screen closes (0 wanted)": inside("calm", tv, e["t_out"] - t0)} if STAY else
                        {"calm 14-26 s into the results screen": inside("calm", tr + CALM[0], tr + CALM[1]) > 0}),
                     "song changes inside the cutscene": inside("song", tv, tr - TOL),
                     "silent ticks (0.1 s) victory .. t_r + 25": inside("silent", tv, tr + QUIET),
                     "calm before t_r + 12": inside("calm", tv, tr + CALM_EARLY)})
    return {"render": os.path.basename(path), "mission ends": rows}


def _main(a):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if a and a[0] == "check":
        for p in a[1:]:
            print(json.dumps(check(p), indent=1))
        return
    from .. import moments as M
    tab = table()
    seen_sz, n_tr, n_un = set(), 0, 0
    for rec, es in sorted(tab.items()):
        sz = os.path.getsize(os.path.join(HERE, "recordings", rec))
        dup = sz in seen_sz                                   # training skips byte-for-byte copies (selftrain.missions)
        seen_sz.add(sz)
        span0 = None
        for e in es:
            if not dup:
                n_un += e["unseen"]
                n_tr += not e["unseen"]
            if span0 is None:
                span0 = [s for s in M._missions(M._events(os.path.join(HERE, "recordings", rec)), end=False)]
            a = span0[e["mission"]][0]
            print(f"{rec[:-6]:34s} m{e['mission']}  victory +{e['t_v'] - a:6.0f} s  results screen +{e['t_r'] - e['t_v']:4.1f} s  "
                  f"results {e['t_out'] - e['t_r']:4.0f} s  {'UNSEEN' if e['unseen'] else 'train '}{'  (copy)' if dup else ''}"
                  f"   render: snippet {rec[9:-6]} {e['mission']} {max(0, int(e['t_v'] - a - 60))} 2.5")
    print(f"\nmission ends: {n_tr} train, {n_un} unseen (byte-for-byte copies not counted)")


if __name__ == "__main__":
    _main(sys.argv[1:])
