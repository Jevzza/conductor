"""The goals tick list (docs/goals.md) on a live-path render (net_director.snippet). 2026-12-10.

User: "When we're going through this data, are we achieving these things? Tick, tick, tick."

  python -m conductor.nn.goal_check [snippet.json]     default: the newest review/live_sim/*.json
  python -m conductor.nn.goal_check board <board.json> the ticks of a scoreboard board (nn/scoreboard.py), with intervals

2026-12-19: with CONDUCTOR_CHECKS_1219=1 the ticks of one render come from the scoreboard's measures too (the part
fits the crowd, music out only in a real lull, unjustified moves a minute, answered exactly once), each with a 95 %
interval; a tick needs the whole interval on the right side of its line. Off (the default) check() is as it was.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIM = os.path.join(HERE, "review", "live_sim")
ANSWER_S = 2.0
# 2026-12-19 user interview (docs/goals.md "How conflicts are settled"): every answer by the next bar line; a remix of up to
# 2 bars answering a moment is the song whole; crowd +/-8 is a medium moment; pile-ups answer the biggest, smaller ones are
# let go for ~8 s; first horde after calm = build then drop (up to 4 s).
BAR_TOL = 0.3            # s: an answer scheduled on the bar line, heard up to this late, is on it
LATE_BAR_S = 0.5         # 2026-12-22 user: a moment with its next bar line closer than this may be answered on the one after it
DEFAULT_BAR = 2.0        # s: a bar when the song's beat grid is unknown (120 bpm, 4/4)
REMIX_BARS = 2.0         # a turn-down this many bars or shorter, answering a moment, is a remix
PILE_S = 8.0             # after an answer, smaller / equal moments are let go this long
BUILD_S = 4.0            # first horde after calm with a build-drop: answered up to this late (and built up to this early)
CROWD_JUMP = 12          # 2026-12-19 user: 8 fired ~5.5/min (flicker); a bigger threshold. Was 8.
# a crowd growing / shrinking by this many near (within CROWD_W s) is a medium moment
CROWD_W = 4.0
TIER_RANK = {"major": 3, "medium": 2, "minor": 1}
# 2026-12-19 training fix, phase A (docs/ARCHITECTURE.md): with CONDUCTOR_CHECKS_1219=1 check() gives the
# ticks from the scoreboard's measures (nn/scoreboard.py), each with its interval. A report switch only: read when check()
# is called, never part of a net's sidecar, never read by training. Off, check() is exactly as before.
_v2 = lambda: os.environ.get("CONDUCTOR_CHECKS_1219", "0") == "1"
# The lines a tick is held to. (measure, "max" | "min", line). The 85 % / 2 % / 0.5 % / 1 a minute lines are proposals of
# 2026-12-19 and are not yet confirmed by the user; the others are the lines the goals already had.
LINES = {
    "G1 the song whole between moments": (("fidget", "max", 1.0), ("whole", "max", 0.10)),
    "G2 answers moments by their weight": (("once", "min", 0.70),),
    "G4 DJ mixing / AI blends everywhere": (("plain", "max", 0.20),),
    "G5 beat-matched": (("onbeat", "min", 0.90),),
    "G7 the part fits the crowd": (("fit", "min", 0.85),),
    "G7b music out only in a real lull": (("silence_bad", "max", 0.02), ("silence_crowd", "max", 0.005)),
    "G8 boss = the whole song at full volume": (("boss", "min", 0.90),),
}


def _wait(c):
    """When a cue is heard after its decision (the cue text is cut at 140 characters: "delay=" may be its end).
    2026-12-19: renders that log the wait as a number ("delay") are read from it; the text was cut off on 20-30 % of the
    switches, which timed them up to ~4 s early. Older renders have no such key and are read as before."""
    if c.get("delay") is not None:
        try:
            return float(c["delay"])
        except (TypeError, ValueError):
            pass
    s = str(c.get("cue", ""))
    try:
        return float(s.split("delay=")[1].split("s")[0]) if "delay=" in s else 0.0
    except ValueError:
        return 0.0


def _title(c):
    """The song a cue plays: the logged title (snippet, 2026-12-19 on) or parsed from the cue text."""
    if c.get("title"):
        return c["title"]
    s = str(c.get("cue", ""))
    if "→ " in s and " @ " in s:
        return s.split("→ ", 1)[1].rsplit(" @ ", 1)[0].strip()
    if "⟲ " in s and " looping" in s:
        return s.split("⟲ ", 1)[1].split(" looping", 1)[0].strip()
    return None


_TRACKS = None


def _tracks():
    """title -> library Track over every playlist (cached analyses only); {} when the library is not there."""
    global _TRACKS
    if _TRACKS is None:
        _TRACKS = {}
        try:
            import contextlib
            import io
            from ..train_libs import _libs
            with contextlib.redirect_stdout(io.StringIO()):
                for _lib, by in _libs().values():
                    for k, v in by.items():
                        _TRACKS.setdefault(k, v)
        except Exception:
            _TRACKS = {}
    return _TRACKS


class Bars:
    """The playing song's bar grid in render seconds, from the cues (what plays from when, from where) and the songs' beat
    grids. Without a grid: DEFAULT_BAR bars, and the "next bar line" is one whole bar on (the latest it could be)."""

    def __init__(self, cues, tracks=None):
        tracks = _tracks() if tracks is None else tracks
        self.segs = sorted(((c["t"] + _wait(c), tracks.get(_title(c)), float(c.get("start") or 0.0))
                            for c in cues if c.get("action", "play") == "play"), key=lambda s: s[0])
        self.ts = [s[0] for s in self.segs]
        self.known = sum(1 for s in self.segs if s[1] is not None)

    def _at(self, T):
        import bisect
        i = bisect.bisect_right(self.ts, T) - 1
        return self.segs[i] if i >= 0 else None

    def bar(self, T) -> float:
        s = self._at(T)
        tempo = float(getattr(s[1], "tempo", 0) or 0) if s else 0.0
        return float(np.clip(240.0 / tempo, 1.0, 6.0)) if tempo > 0 else DEFAULT_BAR

    def next(self, T) -> float:
        """The next bar line at or after render time T."""
        s = self._at(T)
        if s is not None and s[1] is not None and getattr(s[1], "beats", None):
            pos = s[2] + (T - s[0])
            nb = float(s[1].next_bar(pos - 1e-3))       # next_bar falls back to its input past the grid's end
            if nb > pos - 1e-3 + 1e-9:
                return T + max(0.0, nb - pos)
        return T + self.bar(T)

    def due(self, T) -> float:
        """The last bar line an answer to a moment at T may land on: the next one, or, when that is less than LATE_BAR_S
        away (nothing can land on it any more), the one after it."""
        b = self.next(T)
        return self.next(b + 0.05) if b - T < LATE_BAR_S else b


def went_round(r: dict, step: float = 0.5) -> tuple:
    """(times, songs, positions in the song, seconds without a break within one stretch of it: loops.stretches), every `step` s
    of a render, from its cues: what is heard from when, from where. Song None = nothing known to play."""
    from .loops import stretches
    tl = r.get("timeline") or []
    if not tl:
        return np.zeros(0), [], np.zeros(0), np.zeros(0)
    cs = sorted([(float(c["t"]) + _wait(c), c) for c in r.get("cues") or [] if c.get("action", "play") == "play"], key=lambda x: x[0])
    ts = np.arange(0.0, float(tl[-1][0]) + 1e-6, step)
    at = np.searchsorted([h for h, _ in cs], ts, side="right") - 1
    keys = [None if i < 0 or cs[i][1].get("start") is None else cs[i][1].get("key") or _title(cs[i][1]) for i in at]
    pos = np.array([np.nan if k is None else float(cs[i][1]["start"]) + a - cs[i][0] for i, k, a in zip(at, keys, ts)], float)
    return ts, keys, pos, np.asarray(stretches(ts, keys, pos), float)


def stuck_test(r: dict):
    """f(cue): was this song change made with the song stuck - STUCK_S or longer inside one stretch of itself (nn/loops.py),
    an intense part playing? 2026-12-22 user: "blend into another song at that intensity", so it is wanted however
    much of the song is left. False for every cue of a render that does not log the part."""
    from .loops import STUCK_S, UP_ROLES
    from .feedback import ROLES
    c = columns(r)
    if c["part"] is None or not len(c["part"]):
        return lambda q: False
    ts, _, _, s = went_round(r)
    up = [i for i, x in enumerate(ROLES) if x in UP_ROLES]
    last = lambda a, T: a[max(0, int(np.searchsorted(a, T)) - 1)]                                  # (just before: a cue can be heard at once)

    def stuck(q) -> bool:
        T = float(q["t"])
        return bool(not q.get("same_song") and s[ts == last(ts, T)][0] >= STUCK_S
                    and int(c["part"][c["t"] == last(c["t"], T)][0]) in up)
    return stuck


def _crowd8(t, foe, listed):
    """2026-12-19: a crowd growing or shrinking by CROWD_JUMP+ near within CROWD_W s is a medium moment. One per CROWD_W s per
    direction; none within 3 s of a moment the live detector already logged (that one is the moment)."""
    if len(t) < 3:
        return []
    dt = float(np.median(np.diff(t)))
    n = max(1, int(CROWD_W / dt))
    out, last, was, since = [], {1: -1e9, -1: -1e9}, {1: False, -1: False}, {1: 0, -1: 0}
    lt = np.asarray(sorted(x[0] for x in listed), float)
    for k in range(1, len(t)):
        for d in (1, -1):
            w = foe[max(0, k - n, since[d]):k + 1]          # measured from the last one this way: a new +8 / -8 each time
            on = (foe[k] - w.min() if d > 0 else w.max() - foe[k]) >= CROWD_JUMP
            if on and not was[d] and t[k] - last[d] >= CROWD_W:
                if not (len(lt) and np.abs(lt - t[k]).min() <= 3.0):
                    out.append((float(t[k]), "crowd +8" if d > 0 else "crowd -8", "medium"))
                last[d], since[d] = t[k], k
            was[d] = bool(on)
    return out


def horde_moments(t, foe) -> list:
    """[(t, name, tier)] of the hordes and crowds in a render's enemy count, by the live detector's own rule (2026-12-21 user:
    reflex.HORDE_COUNT). Every net is judged on these, whatever crowd moments its own switches let it log."""
    from .. import reflex
    keep, reflex.HORDE_COUNT = reflex.HORDE_COUNT, True
    try:
        m = reflex.Moments()
        m.hist, last = [], None
        for a, v in zip(t, foe):
            m._count(float(v) if v != last else None, float(a))
            last = v
        return [(float(a), n, r) for a, n, r in m.hist]
    finally:
        reflex.HORDE_COUNT = keep


COUNTED = ("horde", "beaten", "crowd", "cleared", "back")     # the moments that come from the enemy count


def recount(tiered: list, t, foe) -> list:
    return sorted([x for x in tiered if x[1] not in COUNTED] + horde_moments(t, foe))


def rescue_hop(cues: list, c: dict, t, foe, boss) -> bool:
    """A quick hop out of a blend whose landing no longer fitted the crowd, onto a part that does (2026-12-21 user: the way out).
    G4 does not count it; any other quick hop counts."""
    from . import gpu_routes as GR
    try:
        if "land_now" not in str(c.get("reason")) or t is None or not len(t):
            return False
        pre = [q for q in cues if q.get("action", "play") == "play" and q["t"] < c["t"] and q.get("key") == c.get("key")]
        st = GR.struct().get(c.get("key"))
        if not pre or st is None:
            return False
        def lands(q):
            return GR.role_at(st, float(q["start"]) + (float(q.get("dur") or 0.0) if q.get("lead") else 0.0) + 0.05)
        k = min(len(t) - 1, max(0, int(np.searchsorted(t, float(c["t"]))) - 1))
        need, was, to = _crowd_need(t, foe, boss if boss is not None else np.zeros(len(t)), k), lands(pre[-1]), lands(c)
        hot, calm = ("horde", "peak"), ("explore", "bridge")
        return need == "hot" and was not in hot and to in hot or need == "calm" and was not in calm and to in calm
    except (KeyError, TypeError, ValueError):
        return False


def _runs(mask):
    """[(i0, i1)] index runs where mask is True (i1 exclusive)."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _crowd(foe, dt):
    """selftrain.crowd_curve on a foe_20 series (0-3): vs the rolling 15 s peak (>= 8), 12+ near = full,
    drops in ~0.5 s, builds over ~4 s."""
    from .selftrain import CROWD_PEAK_S, CROWD_MIN_PEAK, FOLLOW_DOWN, FOLLOW_UP
    n = max(1, int(CROWD_PEAK_S / dt))
    pk = np.array([max(CROWD_MIN_PEAK, float(foe[max(0, k - n):k + 1].max())) for k in range(len(foe))])
    tgt = np.maximum(np.clip((foe / pk - 0.3) / 0.2, 0, 1), np.clip((foe - 6) / 6, 0, 1))
    out, v = np.zeros(len(tgt)), float(tgt[0])
    for k, t in enumerate(tgt):
        v = max(t, v - FOLLOW_DOWN * dt) if t < v else min(t, v + FOLLOW_UP * dt)
        out[k] = 3.0 * v
    return out


def _events(t, crowd, kills):
    """Game changes the music could answer: crowd clears (>= 2.5 -> <= 1), crowd surges (<= 1 -> >= 2.5 within 4 s),
    8+ kills at once. One event per 4 s. (t, kind)."""
    ev, last = [], -1e9
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.1
    w = int(4.0 / dt)
    for k in range(w, len(t)):
        kind = None
        if crowd[k] >= 2.5 and crowd[k - w:k].min() <= 1.0 and crowd[k - 1] < 2.5:
            kind = "surge"
        elif crowd[k] <= 1.0 and crowd[k - w:k].max() >= 2.5 and crowd[k - 1] > 1.0:
            kind = "cleared"
        elif kills[k] >= 8 and kills[k - 1] < 8:
            kind = "kill burst"
        if kind and t[k] - last >= 4.0:
            ev.append((float(t[k]), kind))
            last = t[k]
    return ev


def check(path: str | None = None, tracks: dict | None = None, write: bool = True) -> dict:
    """tracks: title -> library Track for the bar grid and song parts (default: the cached library); write: the
    *_goals.json beside the render."""
    if _v2():                                            # CONDUCTOR_CHECKS_1219=1: the ticks from the scoreboard measures
        return _check_v2(path, tracks, write)
    path = path or max((p for p in glob.glob(os.path.join(SIM, "*.json")) if not p.endswith("_goals.json")), key=os.path.getmtime)
    r = json.load(open(path, encoding="utf-8"))
    tracks = _tracks() if tracks is None else tracks
    tl = np.array(r["timeline"], float)
    t, foe, kills, top, lay, boss = (tl[:, i] for i in range(6))
    dt = float(np.median(np.diff(t)))
    crowd = _crowd(foe, dt)
    mins = max((t[-1] - t[0]) / 60.0, 1e-3)
    # 2026-12-21: a clip from mid-mission lists the moves before its start too (t < 0): they are not in its minutes, not counted
    cues = [c for c in r["cues"] if c.get("net") and c.get("action", "play") == "play" and c["t"] >= t[0] - dt]
    switch = [c for c in cues]
    bars = Bars(r["cues"], tracks)
    # stem moves: the top or drums+bass target moving by >= 0.2 (debounced 2 s)
    stem_t, ref, last = [], (top[0], lay[0]), -1e9
    for k in range(1, len(t)):
        if max(abs(top[k] - ref[0]), abs(lay[k] - ref[1])) >= 0.2 and t[k] - last >= 2.0:
            stem_t.append(float(t[k]))
            ref, last = (top[k], lay[k]), t[k]
    # 2026-12-14: when it is heard (the decision + its wait for the bar), not when it was decided
    move_t = sorted([c["t"] + _wait(c) for c in switch] + stem_t)
    ev = _events(t, crowd, kills)
    # 2026-12-11: a surge / clear is timed where the crowd crosses the line, but it starts where the crowd left its
    # old level - stems that follow the crowd move from there (they were counted as "too early"). Kill bursts: at once.
    def onset(e):
        k = int(np.searchsorted(t, e[0]))
        if e[1] == "kill burst":
            return e[0]
        j = k - 1
        if e[1] == "surge":
            while j > 0 and crowd[j] > 1.0 and t[k] - t[j] < 4.0:
                j -= 1
        else:
            while j > 0 and crowd[j] < 2.5 and t[k] - t[j] < 4.0:
                j -= 1
        return float(t[j])
    answered = [e for e in ev if any(onset(e) <= m <= e[0] + ANSWER_S for m in move_t)]
    # 2026-12-13 moment accents (reflex.py): parts of the song laid over a moment are an answer too. Both counts are shown.
    mo = r.get("moments") or []
    acc = [(m["t"] + (m.get("delay") or 0), str(m.get("move") or "")) for m in mo if m.get("move")]
    acc_t = [a for a, _ in acc]
    with_acc = [e for e in ev if any(onset(e) <= m <= e[0] + ANSWER_S for m in move_t + acc_t)]
    m_hit = [m for m in mo if m.get("move") and (m.get("delay") or 0) <= ANSWER_S]
    # old G2b count (info since 2026-12-19): boss arrives / crowd grows or shrinks by 8+, heard within 2 s / 4 s
    def _jump(e):
        a, b = int(np.searchsorted(t, onset(e))), int(np.searchsorted(t, e[0] + 1.0))
        w = foe[max(0, a - 10):b + 1]
        return float(w.max() - w.min()) if len(w) else 0.0
    big = [e for e in ev if e[1] != "kill burst" and _jump(e) >= 8] + \
        [(float(t[k]), "boss") for k in range(1, len(t)) if boss[k] > 0 and not (boss[max(0, k - 50):k] > 0).any()]
    heard = lambda e, s: any((e[0] if e[1] == "boss" else onset(e)) <= m <= e[0] + s for m in move_t + acc_t)
    big2, big4 = sum(heard(e, 2.0) for e in big), sum(heard(e, 4.0) for e in big)
    # 2026-12-14 user: events in tiers. The tiers as the live detector gives them (reflex.Moments.tier), from the logged moments.
    from ..reflex import Moments, PRIO
    det, tiered = Moments(), []
    for x in sorted((x for x in mo if x.get("name") != "net"), key=lambda x: x["t"]):
        tr = det.tier(x["name"], x["t"])
        tiered.append((x["t"], x["name"], tr))
        if x["name"] in ("crowd", "back"):
            det.crowd_at, det.crowd_from = x["t"], det.crowd_from if det.crowd_from is not None else x["t"]
        elif x["name"] == "cleared":
            det.crowd_from = None
    # 2026-12-19 (G2b merged into G2): a crowd growing / shrinking by 8+ is a medium moment too
    tiered = recount(tiered, t, foe)                      # 2026-12-21 user: hordes from the enemy count; swings of 12 are no moment
    listed = sorted(x for x in tiered if x[2] in ("major", "medium"))
    size = lambda x: (TIER_RANK[x[2]], PRIO.get(x[1].split(" ")[0] if x[1].startswith("crowd") else x[1], 5))
    # build-drop answers: risers laid over the song, and switches into a build / drop / riser part (heard time)
    def _lands(s):
        try:
            return float(s.split("lands in ")[1].split(" s")[0])
        except (IndexError, ValueError):
            return 0.0
    builds = [(a - _lands(s), a) for a, s in acc if "riser" in s] + \
        [(c["t"] + _wait(c), c["t"] + _wait(c) + float(c.get("fade") or 0)) for c in switch
         if any(w in str(c.get("reason", "")) for w in ("build", "riser", "drop")) or "[build/" in str(c.get("cue", ""))
         or "/drop " in str(c.get("cue", ""))]
    first_horde = lambda x: x[1] in ("crowd", "horde") and x[2] == "major"
    def window(x):
        """(earliest, latest) an answer to moment x may be heard: by the next bar line; a first horde after calm with a
        build-drop may build up to BUILD_S early and land up to BUILD_S late."""
        lo, hi = x[0], bars.due(x[0]) + BAR_TOL
        if first_horde(x) and any(x[0] - BUILD_S <= b0 <= x[0] + BUILD_S for b0, _ in builds):
            lo, hi = x[0] - BUILD_S, max(bars.next(x[0]) + BAR_TOL, x[0] + BUILD_S + BAR_TOL)
        return lo, hi
    # remixes: starts of a turn-down (drums, bass or melody below 0.95)
    down_ = (top < 0.95) | (lay < 0.95)
    remix_t = [float(t[a]) for a, _ in _runs(down_)]
    ans = sorted(move_t + acc_t)
    # pile-ups (2026-12-19 "answer the biggest only", ~8 s): a moment inside the 8 s after an answer to a bigger or equal one
    # is let go (not counted either way); a bigger one still counts
    counted, done, let_go = [], [], 0
    for x in listed:
        if any(p[0] <= x[0] <= a + PILE_S and size(p) >= size(x) for p, a in done):
            let_go += 1
            continue
        lo, hi = window(x)
        hit = [a for a in ans if lo <= a <= hi]
        counted.append((x, bool(hit)))
        if hit:
            done.append((x, hit[0]))
    n_t = {tr: sum(1 for x, _ in counted if x[2] == tr) for tr in ("major", "medium")}
    got_t = {tr: sum(1 for x, h in counted if x[2] == tr and h) for tr in ("major", "medium")}
    n_minor = sum(x[2] == "minor" for x in tiered)
    min2 = sum(1 for x in tiered if x[2] == "minor" and any(x[0] <= a <= bars.due(x[0]) + BAR_TOL for a in ans))
    acc_rate = len(acc_t) / mins
    # hits / layers / inserts / remixes: each lands by the next bar after a major / medium moment; one answer per moment -
    # a second within 8 s only if its moment is bigger
    def owner(a):
        c_ = [x for x in listed if window(x)[0] - 0.5 <= a <= window(x)[1]]
        return max(c_, key=size) if c_ else None
    answers = sorted(acc_t + remix_t)
    own = [owner(a) for a in answers]
    on_share = sum(o is not None for o in own) / len(answers) if answers else 1.0
    again = sum(1 for i in range(1, len(answers)) if answers[i] - answers[i - 1] < PILE_S
                and not (own[i] is not None and (own[i - 1] is None or size(own[i]) > size(own[i - 1]))))
    again_share = again / len(answers) if answers else 0.0

    # turn-downs of 2 bars or less answering a listed moment are a remix, not "thinned" / "calm" (G1, G7, G8)
    def excused(mask, extra=None):
        out = np.zeros(len(t), bool)
        for a, b in _runs(mask):
            t0, t1 = float(t[a]), float(t[b - 1]) + dt
            if t1 - t0 > REMIX_BARS * bars.bar(t0) + BAR_TOL:
                continue
            ok = any(window(x)[0] - 0.5 <= t0 <= window(x)[1] for x in listed) or (extra is not None and extra(t0, t1))
            if ok:
                out[a:b] = True
        return out

    g = {}
    info = {}
    def tick(k, ok, measured, note=""):
        g[k] = {"ok": None if ok is None else bool(ok), "measured": measured} | ({"note": note} if note else {})

    c_top = float(np.corrcoef(top, crowd)[0, 1]) if np.std(top) > 1e-6 and np.std(crowd) > 1e-6 else 0.0
    low = float(np.mean(top < 0.6))
    rides = len(stem_t) / mins
    # 2026-12-16 user: a remix that answers a genuine moment is wanted; what "destroys the song" is a stem down with nothing
    # happening. Stems down away from a major / medium moment (not within 10 s after one) <= 10 % of the time, <= 25 % in all.
    # 2026-12-19: a remix of up to 2 bars answering a listed moment (crowd +/-8 included) is the song whole: not counted.
    ex1 = excused(down_)
    big_t = [x[0] for x in listed]
    bt_ = np.asarray(sorted(big_t), float)
    if len(bt_) and len(t) == len(down_):
        k_ = np.searchsorted(bt_, np.asarray(t, float), side="right") - 1
        near_ = (k_ >= 0) & (np.asarray(t, float) - bt_[np.clip(k_, 0, len(bt_) - 1)] <= 10.0)
    else:
        near_ = np.zeros(len(down_), bool)
    d1 = down_ & ~ex1
    thin, off = float(np.mean(d1)), float(np.mean(d1 & ~near_))
    tick("G1 the song whole between moments", off <= 0.10 and thin <= 0.25 and rides <= 6.0,
         f"drums, bass or melody turned down with no major / medium moment in the 10 s before: {off:.0%} of the time (max 10%); in all {thin:.0%} "
         f"(max 25%; {float(np.mean(down_ & ex1)):.0%} more were remixes of 2 bars or less answering a moment), {rides:.1f} such "
         f"changes/min (max 6); (melody vs crowd corr {c_top:.2f}, melody < 0.6 for {low:.0%})")
    n_mm = n_t["major"] + n_t["medium"]
    tick("G2 answers moments by their weight", (got_t["major"] / max(1, n_t["major"]) >= 0.7 and got_t["medium"] / max(1, n_t["medium"]) >= 0.7
                                                and on_share >= 0.8 and again_share <= 0.1) if n_mm else None,
         f"major (first horde after calm, horde beaten, boss): {got_t['major']} of {n_t['major']} answered by the next bar (4 s for a "
         f"first horde's build-drop); medium (grabbed, thrown, down, elites, new special, a horde mid-fight, a crowd): "
         f"{got_t['medium']} of {n_t['medium']} by the next bar (need 70% each); {let_go} more let go in a pile-up (within 8 s of an "
         f"answer to a bigger or equal one); minor: {min2} of {n_minor} answered; {acc_rate:.1f} hits / layers / inserts a minute + "
         f"{len(remix_t) / mins:.1f} remixes, {on_share:.0%} of them by the next bar after a major / medium moment (need 80%), "
         f"{again_share:.0%} a second answer within 8 s, not to a bigger moment (max 10%)",
         "" if bars.known else f"no beat grid for these songs: bars taken as {DEFAULT_BAR:.0f} s")
    info["G2b (merged into G2) big changes, old count"] = {
        "measured": f"{big2} of {len(big)} big changes (boss arrives, crowd grows or shrinks by 8+) heard within 2 s, {big4} within 4 s; "
                    f"of every change: {len(answered)}/{len(ev)} answered" + (f" by the net, {len(with_acc)}/{len(ev)} with the moment "
                    f"accents; {len(m_hit)}/{len(mo)} single moments" if mo else "") + (f" ({', '.join(sorted({e[1] for e in ev}))})" if ev else "")}
    rate = len(move_t) / mins
    info["G3 (merged into G6) audible moves"] = {"measured": f"{rate:.1f} audible moves/min ({len(switch)} switches, {len(stem_t)} remix moves); no count goal"}
    loops_ = {id(c) for c in switch if stays_same_cue(c, t, boss) or rescue_hop(r["cues"], c, t, foe, boss)}   # 2026-12-21: not counted by G4 (docs/goals.md)
    plain = [c for c in switch if (c.get("join") in (None, "cut")) and (c.get("fade") or 0) <= 0.5 and id(c) not in loops_]
    share = len(plain) / max(1, len(switch) - len(loops_))
    kinds = {}
    for c in switch:
        k = c.get("join") or f"{c.get('style')} fade {c.get('fade')}s"
        kinds[k] = kinds.get(k, 0) + 1
    tick("G4 DJ mixing / AI blends everywhere", bool(switch) and share <= 0.2,
         f"{len(plain)}/{len(switch)} switches are plain quick fades/cuts; joins used: {kinds}")
    ph = [c["beat_phase_ms"] for c in switch if c.get("beat_phase_ms") is not None]
    on = float(np.mean(np.array(ph) <= 30)) if ph else 0.0
    tick("G5 beat-matched", bool(ph) and on >= 0.9,
         f"{on:.0%} of {len(ph)} switches within 30 ms of phase" + (f", median {np.median(ph):.0f} ms" if ph else ""))
    # G6 (G3 merged in): a song plays about its own length; it may be left any time it has no part that fits (2026-12-19)
    allc = [c for c in r["cues"] if c.get("action", "play") == "play"]
    def outgoing(c):
        prev = [p for p in allc if p["t"] < c["t"] and _title(p)]
        return tracks.get(_title(prev[-1])) if prev else None
    def situation(T):
        a, b = int(np.searchsorted(t, T - 4.0)), int(np.searchsorted(t, T, side="right"))
        a10 = int(np.searchsorted(t, T - 10.0))
        if b > a and foe[a:b].min() >= 8:
            return "horde"
        if b > a10 and foe[a10:b].max() <= 3:
            return "calm"
        return None
    def fits(tr, sit):
        segs = [s for s in (getattr(tr, "segments", None) or []) if not getattr(s, "skip", False)]
        if sit == "horde":
            return any(s.user_role in ("horde", "peak") or (s.user_role is None and s.role == "combat" and s.label in ("peak", "drop"))
                       for s in segs)
        if sit == "calm":
            return any(s.role == "explore" and s.user_role not in ("horde", "peak", "skirmish") for s in segs)
        return True
    sc = [c for c in switch if not c.get("same_song")]
    stuck = stuck_test(r)                                 # 2026-12-22 user: a stuck song is left for another one, however early
    early_all = [c for c in sc if c.get("song_len") and c["song_s"] < 0.8 * c["song_len"]
                 and not any(abs(c["t"] - e[0]) <= ANSWER_S for e in ev) and not stuck(c)]
    unfit = [c for c in early_all if (lambda tr, s: tr is not None and s is not None and not fits(tr, s))(outgoing(c), situation(c["t"]))]
    early = [c for c in early_all if c not in unfit]
    over = [c for c in sc if c.get("song_len") and c["song_s"] > c["song_len"] + 30]
    end_over = None
    if r["cues"]:
        lc = [c for c in r["cues"] if c.get("song_len")]
        if lc:
            c = lc[-1]
            left = c["song_s"] + (t[-1] - c["t"]) if c.get("same_song") else (t[-1] - c["t"])
            end_over = round(left - c["song_len"], 1) if c.get("same_song") else None
    tick("G6 song changes when due", not early and not over and (end_over is None or end_over <= 30),
         f"{len(sc)} song changes, {len(early)} cut a song short ({len(unfit)} more left early because the song had no part "
         f"fitting the fight / calm: allowed), {len(over)} overstayed"
         + (f"; song still playing {end_over:+.0f} s vs its length at the end" if end_over is not None else ""))
    busy = foe >= 15
    ex7 = excused(top < 0.95)
    calm = float(np.mean((top[busy] < 0.5) & ~ex7[busy])) if busy.any() else 0.0
    calm_x = float(np.mean((top[busy] < 0.5) & ex7[busy])) if busy.any() else 0.0
    tick("G7 never calm in a crowd", calm <= 0.05, f"melody under half volume for {calm:.0%} of the time with 15+ near "
         f"(+{calm_x:.0%} in remixes of 2 bars or less answering a moment: allowed)",
         "" if busy.any() else "never 15+ near in this clip")
    if boss.any():
        bb = boss > 0
        in_build = lambda t0, t1: any(b0 - 0.5 <= t0 <= b1 + REMIX_BARS * bars.bar(t0) for b0, b1 in builds)
        ex8 = excused(np.minimum(top, lay) < 0.9, in_build)
        full = np.minimum(top, lay) >= 0.9
        b = float(np.mean((full | ex8)[bb]))
        tick("G8 boss = the whole song at full volume", b >= 0.9,
             f"drums, bass and melody were all up for {b:.0%} of the time a boss was alive (need 90%; "
             f"{float(np.mean((ex8 & ~full)[bb])):.0%} of it short remixes of 2 bars or less in a build / drop or answering a "
             f"moment); melody lowest {top[bb].min():.0%}, drums + bass lowest {lay[bb].min():.0%}")
    else:
        tick("G8 boss = the whole song at full volume", None, "no boss in this clip")
    tick("G9 seamless (no missed joins)", r.get("missed joins", 0) == 0, f"{r.get('missed joins', 0)} joins missed",
         "offline builds are instant: live misses only show in game logs; vocals by code review")
    tick("G10 the user's ear", None, "not asked yet", "ask the user to listen; never assume")
    n_ok = sum(1 for k, v in g.items() if v["ok"] is True and not k.startswith("G10"))
    n_m = sum(1 for k, v in g.items() if v["ok"] is not None and not k.startswith("G10"))
    out = {"render": os.path.basename(r.get("mp3", path)), "minutes": round(mins, 1),
           "score": f"{n_ok}/8", "measured": n_m, "goals": g, "info": info,
           "bars": f"{bars.known} of {len(bars.segs)} cues on a known beat grid"}
    out["sub"] = _sub(r, tiered)                         # 2026-12-20 pass 24: measured lines under G7 and G1
    if write:
        json.dump(out, open(path[:-5] + "_goals.json", "w", encoding="utf-8"), indent=1)
    return out


# ── 2026-12-19 training fix, phase A: the ticks from the scoreboard's measures ────────────────────────────────────────
# Nothing below is reached by check() unless CONDUCTOR_CHECKS_1219=1. The scoreboard (nn/scoreboard.py) uses the helpers
# here (tiered_of, song_changes) and ticks(); they repeat what check() does inline, and cache/nn/test_fix1219_a*.py holds
# the two to the same numbers on the existing renders.
ORDER = ("G1 the song whole between moments", "G2 answers moments by their weight", "G4 DJ mixing / AI blends everywhere",
         "G5 beat-matched", "G6 song changes when due", "G7 the part fits the crowd", "G7b music out only in a real lull",
         "G8 boss = the whole song at full volume", "G9 seamless (no missed joins)", "G10 the user's ear")
# measure -> (how it is written, the sentence it goes in)
TEXT = {
    "fit": ("share", "the playing part fits the crowd {} of the time"),
    "fit_literal": ("share", "the part fits {} of the time when every silence counts as a miss"),
    "silence": ("share", "all music out {} of the time"),
    "silence_bad": ("share", "all music out outside a real lull {} of the time"),
    "silence_crowd": ("share", "all music out with a crowd or a boss {} of the time"),
    "fidget": ("rate", "{} audible moves a minute with nothing to justify them"),
    "fidget_strict": ("rate", "{} audible moves a minute with no major / medium moment in the 10 s before"),
    "whole": ("share", "drums, bass or melody turned down between moments {} of the time"),
    "once": ("share", "{} of major / medium moments answered by the next bar, exactly once"),
    "answered": ("share", "{} of major / medium moments answered by the next bar"),
    "marks": ("points", "marks training never saw, answered above chance: {}"),
    "marks_seen": ("points", "marks training saw, answered above chance: {}"),
    "plain": ("share", "{} of switches are plain quick fades / cuts"),
    "boss": ("share", "drums, bass and melody all up {} of the time a boss was alive"),
    "onbeat": ("share", "{} of switches within 30 ms of phase"),
    "hits": ("rate", "{} added hits / inserts a minute"),
    "stacked": ("share", "{} of added hits / inserts within 8 s of the one before, not for a bigger moment"),
}


# timeline column name (the render's "timeline cols") -> the short name used here. The first six are in every render;
# "drums target", "part" (index into feedback.ROLES; -1 nothing playing, -2 unknown) and "part ahead" (the part 12 s on
# in the song) are logged from 2026-12-19 on. Readers find columns by name, never by position.
COLS = {"t": "t", "foe_20": "foe", "kills_5s": "kills", "top (melody) target": "mel", "drums+bass (layer) target": "lay",
        "boss": "boss", "drums target": "drums", "part": "part", "part ahead": "ahead", "heard": "heard"}


def columns(r: dict) -> dict:
    """{short name: the render's timeline column as an array, or None when this render does not log it}."""
    names = r.get("timeline cols") or list(COLS)[:6]
    tl = np.asarray(r.get("timeline") or [], np.float64)
    out = {v: None for v in COLS.values()}
    if tl.ndim == 2:
        for i, nm in enumerate(names):
            if nm in COLS and i < tl.shape[1]:
                out[COLS[nm]] = tl[:, i]
    return out


def tiered_of(mo) -> list:
    """[(t, name, tier)] of a render's own logged moments, the tiers as the live detector gives them (what check() does
    inline)."""
    from ..reflex import Moments
    det, tiered = Moments(), []
    for x in sorted((x for x in mo or [] if x.get("name") != "net"), key=lambda x: x["t"]):
        tr = det.tier(x["name"], x["t"])
        tiered.append((x["t"], x["name"], tr))
        if x["name"] in ("crowd", "back"):
            det.crowd_at, det.crowd_from = x["t"], det.crowd_from if det.crowd_from is not None else x["t"]
        elif x["name"] == "cleared":
            det.crowd_from = None
    return tiered


def song_changes(r: dict, tracks: dict | None = None) -> dict:
    """G6's counts on one render, counted exactly as check() counts them: song changes; cut short (before 80 % of the
    song's length, no game change within 2 s, the song had a part that fits and was not stuck: stuck_test); left early because it had none
    (allowed); overstayed (> 30 s past its length); how far past its length the last song is at the end."""
    tracks = _tracks() if tracks is None else tracks
    tl = np.array([row[:3] for row in r["timeline"]], float)
    t, foe, kills = tl[:, 0], tl[:, 1], tl[:, 2]
    dt = float(np.median(np.diff(t)))
    ev = _events(t, _crowd(foe, dt), kills)
    switch = [c for c in r["cues"] if c.get("net") and c.get("action", "play") == "play"]
    allc = [c for c in r["cues"] if c.get("action", "play") == "play"]

    def outgoing(c):
        prev = [p for p in allc if p["t"] < c["t"] and _title(p)]
        return tracks.get(_title(prev[-1])) if prev else None

    def situation(T):
        a, b = int(np.searchsorted(t, T - 4.0)), int(np.searchsorted(t, T, side="right"))
        a10 = int(np.searchsorted(t, T - 10.0))
        if b > a and foe[a:b].min() >= 8:
            return "horde"
        if b > a10 and foe[a10:b].max() <= 3:
            return "calm"
        return None

    def fits(tr, sit):
        segs = [s for s in (getattr(tr, "segments", None) or []) if not getattr(s, "skip", False)]
        if sit == "horde":
            return any(s.user_role in ("horde", "peak") or (s.user_role is None and s.role == "combat" and s.label in ("peak", "drop"))
                       for s in segs)
        if sit == "calm":
            return any(s.role == "explore" and s.user_role not in ("horde", "peak", "skirmish") for s in segs)
        return True
    sc = [c for c in switch if not c.get("same_song")]
    stuck = stuck_test(r)                                 # 2026-12-22 user: a stuck song is left for another one, however early
    early_all = [c for c in sc if c.get("song_len") and c["song_s"] < 0.8 * c["song_len"]
                 and not any(abs(c["t"] - e[0]) <= ANSWER_S for e in ev) and not stuck(c)]
    unfit = [c for c in early_all if (lambda tr, s: tr is not None and s is not None and not fits(tr, s))(outgoing(c), situation(c["t"]))]
    early = [c for c in early_all if c not in unfit]
    over = [c for c in sc if c.get("song_len") and c["song_s"] > c["song_len"] + 30]
    end_over = None
    lc = [c for c in r["cues"] if c.get("song_len")]
    if lc:
        c = lc[-1]
        left = c["song_s"] + (t[-1] - c["t"]) if c.get("same_song") else (t[-1] - c["t"])
        end_over = round(float(left - c["song_len"]), 1) if c.get("same_song") else None
    return {"song changes": len(sc), "cut short": len(early), "left early": len(unfit), "overstayed": len(over), "end over": end_over}


def _side(m, how: str, line: float):
    """A tick from a measure and its interval: True only if the whole interval meets the line, False only if the whole
    interval misses it, otherwise None ("?"). No data = None."""
    if not m or m.get("value") is None:
        return None
    lo = m["value"] if m.get("lo") is None else m["lo"]
    hi = m["value"] if m.get("hi") is None else m["hi"]
    if how == "min":
        return True if lo >= line else False if hi < line else None
    return True if hi <= line else False if lo > line else None


def _pc(x: float) -> str:
    """A share as a percentage: one decimal under 10 % ("0.5", "2"), none from there on ("63")."""
    s = f"{100 * x:.1f}" if abs(x) < 0.0995 else f"{100 * x:.0f}"
    return s[:-2] if s.endswith(".0") else s


def _say(key: str, m) -> str:
    """A measure in words, with its interval: "the playing part fits the crowd 63 % [55, 71] of the time"."""
    kind, text = TEXT[key]
    if not m or m.get("value") is None:
        return text.format("(no data)")
    v, lo, hi = m["value"], m.get("lo"), m.get("hi")
    f = _pc if kind == "share" else (lambda x: f"{x:.2f}") if kind == "rate" else (lambda x: f"{100 * x:+.0f}")
    unit = " %" if kind == "share" else "" if kind == "rate" else " points"
    return text.format(f"{f(v)}{unit}" + (f" [{f(lo)}, {f(hi)}]" if lo is not None and hi is not None else ""))


def _need(how: str, line: float, key: str) -> str:
    if TEXT[key][0] == "rate":
        return f"(max {line:g} a minute)" if how == "max" else f"(need {line:g} a minute)"
    return f"(max {_pc(line)} %)" if how == "max" else f"(need {_pc(line)} %)"


def ticks(board: dict) -> dict:
    """The tick list from a scoreboard board (nn/scoreboard.py: board.json of a net, or the one-render board that
    check() builds with CONDUCTOR_CHECKS_1219=1). The same shape as check() returns, plus "measures". A tick needs its
    measure's whole 95 % interval on the right side of the line; an interval that straddles the line is "?"."""
    M, C = board.get("measures") or {}, board.get("counts") or {}
    miss = board.get("missing") or {}
    g, info = {}, {}

    def tick(k, ok, measured, note=""):
        g[k] = {"ok": None if ok is None else bool(ok), "measured": measured} | ({"note": note} if note else {})

    for k in ORDER:
        if k in LINES:
            oks = [_side(M.get(key), how, line) for key, how, line in LINES[k]]
            ok = False if any(o is False for o in oks) else True if all(o is True for o in oks) else None
            said = "; ".join(f"{_say(key, M.get(key))} {_need(how, line, key)}" for key, how, line in LINES[k])
            note = ""
            if k.startswith(("G7 ", "G7b ")) and miss.get("part"):
                ok, note = None, "part / drums not logged in this render"
            elif k.startswith("G8 ") and miss.get("drums"):
                ok, note = (None if ok is True else ok), "part / drums not logged in this render: melody and drums + bass only"
            elif k.startswith("G8 ") and (M.get("boss") or {}).get("value") is None:
                said, note = "no boss in these renders", ""
            tick(k, ok, said, note)
        elif k.startswith("G6"):
            if C.get("renders"):
                bad_end = int(C.get("ends over") or 0)
                tick(k, C.get("cut short", 0) == 0 and C.get("overstayed", 0) == 0 and bad_end == 0,
                     f"{C.get('song changes', 0)} song changes, {C.get('cut short', 0)} cut a song short ({C.get('left early', 0)} more left "
                     f"early because the song had no part fitting the fight / calm: allowed), {C.get('overstayed', 0)} overstayed"
                     + (f"; {bad_end} renders end with a song more than 30 s past its length" if bad_end else "")
                     + f" (counted over {C['renders']} render{'s' if C['renders'] != 1 else ''})")
            else:
                tick(k, None, "no data")
        elif k.startswith("G9"):
            if C.get("renders"):
                tick(k, C.get("missed joins", 0) == 0, f"{C.get('missed joins', 0)} joins missed over {C['renders']} render{'s' if C['renders'] != 1 else ''}",
                     "offline builds are instant: live misses only show in game logs; vocals by code review")
            else:
                tick(k, None, "no data")
        else:
            tick(k, None, "not asked yet", "ask the user to listen; never assume")
    for key, name in (("silence", "silence, all of it"), ("fit_literal", "fit, every silence a miss"),
                      ("fidget_strict", "moves with no moment before them"), ("answered", "moments answered at all"),
                      ("marks", "marks never trained on"), ("marks_seen", "marks trained on"),
                      ("hits", "added hits a minute"), ("stacked", "added hits stacked on the last one")):
        info[name] = {"measured": _say(key, M.get(key))}
    if board.get("notes"):
        info["notes"] = {"measured": "; ".join(str(x) for x in board["notes"])}
    n_ok = sum(1 for k, v in g.items() if v["ok"] is True and not k.startswith("G10"))
    n_m = sum(1 for k, v in g.items() if v["ok"] is not None and not k.startswith("G10"))
    return {"render": board.get("render") or board.get("tag") or "?", "minutes": board.get("minutes"),
            "score": f"{n_ok}/{len(ORDER) - 1}", "measured": n_m, "goals": g, "info": info, "bars": board.get("bars", ""),
            "measures": {k: {x: v.get(x) for x in ("value", "lo", "hi", "n")} for k, v in M.items()}}


def _check_v2(path: str | None = None, tracks: dict | None = None, write: bool = True) -> dict:
    """check() with CONDUCTOR_CHECKS_1219=1: one render through the scoreboard's measures (nn/scoreboard.measures), the
    intervals from its own minutes only (one render, one seed), then ticks()."""
    from . import scoreboard as SB
    path = path or max((p for p in glob.glob(os.path.join(SIM, "*.json")) if not p.endswith("_goals.json")), key=os.path.getmtime)
    r = json.load(open(path, encoding="utf-8"))
    tracks = _tracks() if tracks is None else tracks
    out = ticks(SB.board_of_render(r, tracks))
    out["render"] = os.path.basename(r.get("mp3", path))
    out["sub"] = _sub(r, tiered_of(r.get("moments")))         # 2026-12-20 pass 24: measured lines under G7 and G1
    if write:
        json.dump(out, open(path[:-5] + "_goals.json", "w", encoding="utf-8"), indent=1)
    return out


# ── 2026-12-20 pass 24: two measured lines under G7 and G1 (docs/goals.md "Change before the song does", "Move size by
# situation"). Not ticks: no line is set yet. Read from the render's timeline ("part", "part ahead": the part 12 s on).
AHEAD_LOOK_S = 12.0      # the render logs the part this far ahead
OWN_TOL = (1.5, 0.5)     # a part change this close after / before a net move is the net's own, not the song's


def _crowd_need(t, foe, boss, k):
    """What the crowd needs at timeline row k: "hot" (8+ near over 4 s, or a boss), "calm" (3 or fewer for 10 s), None."""
    a4, a10 = int(np.searchsorted(t, t[k] - 4.0)), int(np.searchsorted(t, t[k] - 10.0))
    if boss is not None and (boss[a4:k + 1] > 0).any():
        return "hot"
    if float(foe[a4:k + 1].mean()) >= 8:
        return "hot"
    if float(foe[a10:k + 1].max()) <= 3 and not (boss is not None and (boss[a10:k + 1] > 0).any()):
        return "calm"
    return None


def ahead_sub(r: dict, tiered=None) -> dict:
    """{"G7": [line], "G1": [line]}: how often the song ran into a part that doesn't fit (a change of part kind, calm <->
    intense, that no net move made, into music that doesn't fit the crowd), against the times the net left before such a
    part (a net move heard while the part 12 s on is of the other kind and won't fit the crowd then), and the seconds of
    misfit music heard after running in; and in-song jumps a minute with no intensity reason (the part playing doesn't
    fit, the part ahead won't, a major moment in the 4 s before, or the song is within 20 s of its end)."""
    cl = columns(r)
    t, foe, boss, part, ahd = cl["t"], cl["foe"], cl["boss"], cl["part"], cl["ahead"]
    if t is None or part is None or ahd is None or len(t) < 3:
        return {"G7": ["ran into a misfit part: not measurable (part / part ahead not logged in this render)"],
                "G1": ["in-song jumps with no intensity reason: not measurable (part not logged in this render)"]}
    mins = max((t[-1] - t[0]) / 60.0, 1e-3)
    net = [c for c in r["cues"] if c.get("net") and c.get("action", "play") == "play" and t[0] - 1.0 <= float(c["t"]) <= t[-1]]
    heard = np.array(sorted(float(c["t"]) + _wait(c) for c in net), float)
    # 2026-12-20 review: a part change is the net's own when a net move was under way at it - heard by then, landed (start +
    # its length) no more than OWN_TOL[1] before it; a long AI blend lands its new part at its end, not where it was heard
    span_ = np.array([(float(c["t"]) + _wait(c), float(c["t"]) + _wait(c) + float(c.get("dur") or 0.0)) for c in net], float).reshape(-1, 2)
    up, ok = part >= 3, part >= 0
    mis = lambda role_up, nd: nd is not None and (nd == "calm") == bool(role_up)
    ran, ran_s = 0, 0.0
    for k in range(1, len(t)):
        if not (ok[k] and ok[k - 1]) or up[k] == up[k - 1]:
            continue
        if len(span_) and ((span_[:, 0] <= t[k] + OWN_TOL[1]) & (span_[:, 1] >= t[k] - OWN_TOL[0])).any():
            continue                                          # the net's own move made this change
        if not mis(up[k], _crowd_need(t, foe, boss, k)):
            continue
        ran += 1
        j = k
        while j + 1 < len(t) and ok[j + 1] and up[j + 1] == up[k] and mis(up[k], _crowd_need(t, foe, boss, j + 1)):
            j += 1
        ran_s += float(t[j] - t[k])
    avoided = 0
    for h in heard:
        k = int(np.searchsorted(t, h)) - 1
        if k < 0 or not ok[k] or ahd[k] < 0 or (ahd[k] >= 3) == up[k]:
            continue
        k12 = int(np.searchsorted(t, t[k] + AHEAD_LOOK_S))
        if k12 < len(t) and mis(ahd[k] >= 3, _crowd_need(t, foe, boss, k12)):
            avoided += 1
    n_into = ran + avoided
    g7 = (f"ran into a misfit part: {ran} of {n_into} part changes into music that doesn't fit the crowd were not left before "
          f"the line ({ran / n_into:.0%}); {ran_s:.0f} s of misfit music heard after them") if n_into else \
        "ran into a misfit part: no part change into music that doesn't fit the crowd in this render"
    majors = [x[0] for x in (tiered or []) if x[2] == "major"]
    insong = [c for c in net if c.get("same_song") and "insert" not in str(c.get("reason", ""))]
    no_reason = 0
    for c in insong:
        T = float(c["t"])
        k = max(0, int(np.searchsorted(t, T)) - 1)
        nd = _crowd_need(t, foe, boss, k)
        why = ok[k] and mis(up[k], nd)
        k12 = int(np.searchsorted(t, T + AHEAD_LOOK_S))
        why = why or (ok[k] and ahd[k] >= 0 and (ahd[k] >= 3) != up[k] and k12 < len(t) and mis(ahd[k] >= 3, _crowd_need(t, foe, boss, k12)))
        why = why or any(T - 4.0 <= x <= T + 0.5 for x in majors)
        try:
            why = why or float(c.get("song_len") or 1e9) - float(c.get("at") or 0.0) < 20.0
        except (TypeError, ValueError):
            pass
        no_reason += not why
    g1 = f"in-song jumps with no intensity reason: {no_reason / mins:.2f} a minute ({no_reason} of {len(insong)} in-song jumps)"
    return {"G7": [g7], "G1": [g1]}


HUB_CALM_SHARE = 0.75                                      # (net_director.HUB_CALM_SHARE: calm songs this share of hub time)


def stays_same_cue(c: dict, t, boss) -> bool:
    """G4 does not count this switch: a jump that stays at the same intensity (2026-12-21 user). Not known: it counts."""
    try:
        k = min(len(t) - 1, max(0, int(np.searchsorted(t, float(c["t"]))) - 1)) if t is not None and len(t) else None
        return bool(loop_of(c, bool(k is not None and boss is not None and boss[k] > 0)))
    except Exception:
        return False


def _is_hub(r: dict):
    """True when the render's stretch is time on the ship (moments.hub_spans: a whole stretch), None when unknown."""
    from .. import moments as M
    rec, span = r.get("recording"), r.get("span")
    if not rec:
        return None
    fs = sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                       "recordings", "darktide_*.jsonl")))
    p = next((f for f in fs if str(rec) in f), None)        # (a snippet's own json names the recording as it was asked for)
    if p is None:
        return None
    hub = M.hub_spans(p)
    if not hub:
        return False
    if not span:                                           # a snippet's json: its mission number, as snippet counts them
        if r.get("mission") is None:
            return None
        ms = [s_ for s_ in M._missions(M._events(p), end=False) if s_[1] - s_[0] > 120]
        k = int(r["mission"])
        if not 0 <= k < len(ms):
            return None
        span = ms[k]
    return any(abs(float(a) - float(span[0])) < 1.0 for a, _ in hub)


def hub_sub(r: dict) -> list:
    """2026-12-20 pass 24 (hub measured, no line yet): on a render of hub time, the share of its seconds on calm songs
    (feedback.calm_song; the bar is HUB_CALM_SHARE) and on calm parts (explore / bridge), and the seconds of music out."""
    if not _is_hub(r):
        return []
    from . import feedback as FB
    cl = columns(r)
    t, part, mel, lay = cl["t"], cl["part"], cl["mel"], cl["lay"]
    if t is None or len(t) < 3:
        return ["hub: not measurable (no timeline)"]
    dt = np.diff(t, append=t[-1] + (t[-1] - t[-2]))
    plays = sorted((float(c["t"]) + _wait(c), c.get("key")) for c in r.get("cues") or []
                   if c.get("action", "play") == "play" and c.get("key"))
    key_at = [None] * len(t)
    j, k_ = 0, None
    for i, ti in enumerate(t):
        while j < len(plays) and plays[j][0] <= ti:
            k_ = plays[j][1]
            j += 1
        key_at[i] = k_
    known = np.array([k is not None for k in key_at], bool)
    calm_s = float(sum(dt[i] for i, k in enumerate(key_at) if k is not None and FB.calm_song(k)))
    tot = float(dt[known].sum()) or 1e-9
    out = [f"hub: {calm_s / tot:.0%} of {tot:.0f} s on calm songs (bar {HUB_CALM_SHARE:.0%})"]
    if part is not None:
        ok = part >= 0
        out.append(f"hub: {float(dt[ok & (part <= 1)].sum()) / max(1e-9, float(dt[ok].sum())):.0%} of the time on calm parts (explore / bridge)")
    if mel is not None and lay is not None:
        out.append(f"hub: {float(dt[(mel < 0.05) & (lay < 0.05)].sum()):.0f} s of music out")
    return out


# ── 2026-12-21 pass 25 (docs/goals.md "Staying at the same intensity"): the jumps inside a song that stay at the same
# intensity, judged with the teachers' own window (nn/loops.py) and crowd test (nn/feedback.need_at) ─────────────────
def loop_of(c: dict, boss: bool = False, hub: bool = False):
    """A cue as a jump that stays at the same intensity: {"sw", "land": when it is heard / has landed (render s), "bars", "bar",
    "next": when the song would have reached its next part of the other kind (render s, None: not within feedback.HOT_S),
    "to": the role it lands on, "now": the role it left, "left": song s left at the switch}. False: a song change or a
    change of intensity. None: not known (an older render, or a song without a structure)."""
    from . import gpu_routes as GR, loops as LP, feedback as FB
    if not c.get("net") or c.get("action", "play") != "play" or not c.get("same_song"):
        return False
    st = GR.struct().get(c.get("key"))
    if st is None or c.get("at") is None or c.get("start") is None:
        return None
    sw = float(c["t"]) + _wait(c)
    dur = float(c.get("dur") or 0.0)
    land = sw + (dur if c.get("lead") else 0.0)
    p, t_in = float(c["at"]) - _wait(c), float(c["start"]) + (land - sw)
    now, to = GR.role_at(st, p), GR.role_at(st, t_in + 0.05)
    if LP.hot(now) != LP.hot(to) or boss and GR.at_peak(c["key"], t_in + 0.05) and not GR.at_peak(c["key"], p):
        return False
    bar = LP.bar_of(st)
    n = LP.next_other(st, p, LP.hot(now), hub and now in LP.CALM_ROLES)
    joined = str(c.get("join") or "")
    return {"sw": sw, "land": land, "bar": bar, "now": now, "to": to, "left": float(st["len"]) - float(c["at"]),
            "bars": dur / bar if c.get("lead") or joined.startswith("xfade") else 0.0,
            "next": None if n is None or n[0] - p > FB.HOT_S else float(c["t"]) + (n[0] - p)}


def _need_ahead(t, foe, boss, x: float):
    """feedback.need_at on a render's timeline: what the crowd needs when a part starts at x ("hot" / "calm" / None in between),
    "?" when the render does not reach that far."""
    from . import feedback as FB
    if x + FB.CROWD_S > t[-1] + 0.5:
        return "?"
    w = lambda a, b: slice(int(np.searchsorted(t, x + a)), max(int(np.searchsorted(t, x + a)) + 1, int(np.searchsorted(t, x + b))))
    b_ = boss if boss is not None else np.zeros(len(t))
    after, before, soon = w(0.0, FB.CROWD_S), w(-10.0, 0.0), w(0.0, FB.FORESEE_S)
    if (b_[after] > 0).any() or float(foe[after].mean()) >= FB.HOT_NEAR:
        return "hot"
    if float(foe[before].max()) <= FB.LULL_NEAR and not (b_[before] > 0).any():
        dt = float(np.median(np.diff(t))) or 0.1
        held = max((e - a for a, e in _runs(foe[soon] >= FB.HOT_NEAR)), default=0) * dt
        return None if held >= FB.HOT_HOLD_S or (b_[soon] > 0).any() else "calm"
    return None


def _off_level(cl: dict, c: dict, L: dict):
    """Seconds of this same-intensity jump's blend in which another intensity was heard, or None (an older render)."""
    h, t = cl.get("heard"), cl["t"]
    if h is None:
        return None
    want = {"explore": 0, "bridge": 0, "skirmish": 1, "horde": 2, "peak": 2}
    ks = [want[x] for x in (L["now"], L["to"]) if x in want]
    q = (t >= float(c["t"])) & (t < float(c["t"]) + _wait(c) + float(c.get("dur") or 0.0)) & (h >= 0)
    if not ks or not q.any():
        return None
    return float(((h[q] < min(ks)) | (h[q] > max(ks))).sum() * np.median(np.diff(t)))


def _one_level(cl, c, L) -> bool:
    from .heard import TOL_S
    x = _off_level(cl, c, L)
    return x is not None and x <= TOL_S


def loop_rows(r: dict) -> list:
    """[(cue, loop_of's dict, verdict)] of a render's same-intensity jumps. needed: the song's next part would not have fitted
    the crowd as it arrived, and the jump landed before it, not more than loops.EARLY_BARS bars early (also: up from a
    skirmish part with a crowd on, off the song's last 20 s, and in the hub onto a calm part); late: it landed after that part
    had started; early: more bars before it than that; needless: nothing was wrong; unknown: the render ends too soon."""
    from . import loops as LP
    cl = columns(r)
    t, foe, boss = cl["t"], cl["foe"], cl["boss"]
    if t is None or len(t) < 3:
        return []
    hub = bool(_is_hub(r))
    out = []
    for c in r.get("cues") or []:
        if float(c["t"]) < float(t[0]) - 0.11:            # before the clip: no crowd is known there
            continue
        k = min(len(t) - 1, max(0, int(np.searchsorted(t, float(c["t"]))) - 1))
        L = loop_of(c, bool(boss is not None and boss[k] > 0), hub)
        if not L:
            continue
        v = "needless"
        if L["left"] < 20.0 or hub and L["now"] not in LP.CALM_ROLES and L["to"] in LP.CALM_ROLES or \
                not hub and L["now"] == "skirmish" and L["to"] in ("horde", "peak") and _crowd_need(t, foe, boss, k) == "hot":
            v = "needed"
        elif L["next"] is not None and not (not hub and L["to"] == "skirmish" and _need_ahead(t, foe, boss, L["next"]) == "hot"):
            nd = "calm" if hub else _need_ahead(t, foe, boss, L["next"])
            if nd == "?":
                v = "unknown"
            elif nd is not None and (nd == "calm") == (hub or not LP.hot(L["now"])):
                late_ = L["land"] > L["next"] + LP.LAND_TOL and not _one_level(cl, c, L)   # 2026-12-21: nothing else was heard: in time
                v = "late" if late_ else \
                    "early" if L["land"] < L["next"] - LP.early(L["bar"]) else "needed"
        out.append((c, L, v))
    return out


def loop_sub(r: dict) -> dict:
    """{"G4": [line], "G7": [line]}: the same-intensity jumps by verdict and length, and the fit outside / inside blends."""
    cl = columns(r)
    t, foe, boss, part = cl["t"], cl["foe"], cl["boss"], cl["part"]
    if t is None or part is None or len(t) < 3:
        return {}
    rows = loop_rows(r)
    n = {v: sum(x[2] == v for x in rows) for v in ("needed", "needless", "late", "early", "unknown")}
    longer = sum(x[1]["bars"] > 2.1 for x in rows)
    mins = max((t[-1] - t[0]) / 60.0, 1e-3)
    unk = sum(loop_of(c) is None for c in r.get("cues") or [])
    g4 = [f"jumps that stay at the same intensity: {len(rows)} ({len(rows) / mins:.2f} a minute)" + (f"; {unk} more not known" if unk else ""),
          f"... needed, landed in time: {n['needed']}", f"... needless: {n['needless']}", f"... late (landed after the misfit part began): {n['late']}",
          f"... too early (more than 2 bars before it): {n['early']}" + (f"; not judged (the render ends): {n['unknown']}" if n["unknown"] else ""),
          f"... longer than 2 bars: {longer} (fine if they sound the same all the way)"]
    offs = [x for x in (_off_level(cl, c_, L_) for c_, L_, _ in rows) if x is not None]
    if offs:
        from .heard import TOL_S
        g4.append(f"... another intensity heard on the way: {sum(x > TOL_S for x in offs)} of {len(offs)}, {sum(offs):.0f} s in all (goal 0)")
    spans = [(float(c["t"]) + _wait(c), float(c["t"]) + _wait(c) + float(c.get("dur") or c.get("fade") or 0.0)) for c in r.get("cues") or []
             if c.get("net") and c.get("action", "play") == "play"]
    inside = np.zeros(len(t), bool)
    for a, b in spans:
        inside |= (t >= a) & (t <= b)
    nd = [_crowd_need(t, foe, boss, k) for k in range(len(t))]
    know = np.array([x is not None for x in nd], bool) & (part >= 0)
    fit = np.array([x == "hot" and q >= 4 or x == "calm" and 0 <= q < 3 for x, q in zip(nd, part)], bool)
    if cl.get("heard") is not None:                      # during a blend: what is heard, not the incoming part alone
        h_ = cl["heard"]
        fit = np.where(h_ >= 0, np.array([x == "hot" and q == 2 or x == "calm" and (q == 0 or q == 1 and pt == 2) for x, q, pt in zip(nd, h_, part)], bool), fit)
    say = lambda m: f"{float(fit[m & know].mean()):.0%} of {float((m & know).sum()) * mins * 60.0 / len(t):.0f} s" if (m & know).any() else "-"
    return {"G4": g4, "G7": [f"the part fits a crowd / a real lull: outside blends {say(~inside)}, inside blends {say(inside)}"]}


def _sub(r: dict, tiered=None) -> dict:
    try:
        out = ahead_sub(r, tiered)
    except Exception as e:                               # a measure that can't be read never costs the tick list
        out = {"G7": [f"ran into a misfit part: not measured ({type(e).__name__}: {e})"]}
    try:
        out.setdefault("G7", []).extend(hub_sub(r))
    except Exception as e:
        out.setdefault("G7", []).append(f"hub: not measured ({type(e).__name__}: {e})")
    try:                                                 # 2026-12-21 pass 25
        for k_, ls_ in loop_sub(r).items():
            out.setdefault(k_, []).extend(ls_)
    except Exception as e:
        out.setdefault("G4", []).append(f"jumps that stay at the same intensity: not measured ({type(e).__name__}: {e})")
    return out


def show(out: dict) -> str:
    lines = [f"{out['render']}  ({out['minutes']} min)  ticks {out['score']} machine goals ({out.get('measured', '?')} measurable) + G10 the ear"]
    sub = out.get("sub") or {}
    for k, v in out["goals"].items():
        mark = "✓" if v["ok"] is True else "✗" if v["ok"] is False else "?"
        lines.append(f"  {mark} {k}: {v['measured']}" + (f"  [{v['note']}]" if v.get("note") else ""))
        for s_ in sub.get(k.split(" ", 1)[0], ()):           # 2026-12-20: measured sub-lines (not ticks)
            lines.append(f"      - {s_}  [measured, no line yet]")
    for k, v in (out.get("info") or {}).items():
        lines.append(f"  i {k}: {v['measured']}  [info, not a tick]")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) > 2 and sys.argv[1] == "board":     # python -m conductor.nn.goal_check board <board.json> (nn/scoreboard.py)
        print(show(ticks(json.load(open(sys.argv[2], encoding="utf-8")))))
    else:
        print(show(check(sys.argv[1] if len(sys.argv) > 1 else None)))
