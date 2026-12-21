"""What the user wants, as wins and losses the net learns from. Training only: nothing here runs in the game.

2026-12-13 user: "you keep avoiding actually putting my feedback points in as training and keep doing it as deterministic
stuff ... No administration shackles. Any shackles that you already have in place I need you to remove and find a way to
train those rules for the AI."

One entry of POINTS per thing the user said: when it applies, which moves win, which lose. A new point is a new entry - it
changes the learning only, not the renders, so it costs a relearn and not a whole run. The net gets every kind of move offered
(conductor_net.candidates with CONDUCTOR_FREE), also the bad ones, and `exam` counts on missions it never trained on how often
it still picks a losing one with no rule in the way.

`table` is what the net itself sees of a move, live as well: what kind of part is playing, what kind it would land in, whether
the song has anything bigger. The old rules read exactly this; the net never could."""
from __future__ import annotations

import os

import numpy as np

ROLES = ("explore", "bridge", "build", "skirmish", "horde", "peak")
SKIRMISH, HORDE = 3, 4
PLACES = ("hot", "bridge", "calm")                       # sections.kind_of
COLS = [f"lands {r}" for r in ROLES] + [f"lands {p}" for p in PLACES] + \
    ["song change", "in-song", "stems", "starts on bar", "lands on bar", "bars long", "lands at peak", "music left"] + \
    [f"now {r}" for r in ROLES] + [f"now {p}" for p in PLACES] + \
    ["song has horde+", "song has skirmish+", "song has calm", "at peak", "since move", "known"] + \
    ["song has peak", "lands after", "new song has horde+"]                     # 2026-12-14; new ones go last: an older net reads the first ones only
from .tiers import COLS as _TCOLS                                               # 2026-12-14 event tiers (nn/tiers.py)
TB = len(COLS)
COLS = COLS + _TCOLS + ["intense part in", "song played lately", "calm part in", "stems melody out", "stems clash", "music out"]   # 2026-12-14: how soon the calm part runs into an intense one;
#                                                          how often a new song already played this session (0..3+);
#                                                          2026-12-15: how soon the intense part runs into a calm one
TE = TB + len(_TCOLS)
from . import state_in as _SI                                                   # 2026-12-19 (plan B2): the net's own state
if _SI.MUSIC_BACK:                                       # CONDUCTOR_MUSIC_BACK=1: the row is the "music back on the next bar" move
    COLS = COLS + ["music back"]
N = len(COLS)
C = {c: i for i, c in enumerate(COLS)}
BAR_TOL = 0.08
END_S = 18.0


def _song(key: str, st: dict) -> dict:
    from . import gpu_routes as GR
    f = st.get("_fb")
    if f is None:
        db = np.asarray(st["db"], np.float64)
        f = st["_fb"] = {"db": db, "bar": float(np.median(np.diff(db))) if len(db) > 8 else None,
                         "big": bool(GR.parts(key, True, True)), "hot": bool(GR.parts(key, True)), "calm": bool(GR.parts(key, False)),
                         "peak": bool(GR.peaks(key)) and bool(GR.parts(key, True, True))}
    return f


def _on(f: dict, t: float) -> bool:
    if f["bar"] is None:
        return True                                      # no bar grid to be off
    i = int(np.searchsorted(f["db"], t))
    return any(abs(f["db"][j] - t) <= BAR_TOL for j in (i - 1, i) if 0 <= j < len(f["db"]))


HOT_S = 24.0


def _hot_in(st, p: float, rate: float = 1.0) -> float:
    """1 = the calm part playing is about to run into an intense part of the song, 0 = not within HOT_S s (or it's intense now)."""
    from . import gpu_routes as GR
    up = lambda r: r in ("skirmish", "horde", "peak")
    if up(GR.role_at(st, p)):
        return 0.0
    nxt = next((s[0] for s in st["sec"] if s[0] > p + 0.05 and up(s[2])), None)
    return 0.0 if nxt is None else float(max(0.0, 1.0 - (nxt - p) / rate / HOT_S))


def _calm_in(st, p: float, rate: float = 1.0) -> float:
    """2026-12-15 user: the mirror of _hot_in - 1 = the intense part playing is about to run into a calm part of the song, 0 = not
    within HOT_S s (or it's calm now)."""
    from . import gpu_routes as GR
    up = lambda r: r in ("skirmish", "horde", "peak")
    if not up(GR.role_at(st, p)):
        return 0.0
    nxt = next((s[0] for s in st["sec"] if s[0] > p + 0.05 and not up(s[2])), None)
    return 0.0 if nxt is None else float(max(0.0, 1.0 - (nxt - p) / rate / HOT_S))


def plays(m: dict, key: str) -> int:
    """How often this song already started lately. Live: the director counts (m["plays"]); training: made up per moment
    (m["plays_seed"]), as a session would have it - most songs not yet, some once, a few again and again."""
    if "plays" in m:
        return int(m["plays"].get(key, 0))
    if "plays_seed" in m:
        import zlib
        u = (zlib.crc32(f"{key}|{m['plays_seed']}".encode()) % 1000) / 1000.0
        return 0 if u < 0.6 else 1 if u < 0.8 else 2 if u < 0.9 else 3
    return 0


def table(m: dict, cands: list) -> np.ndarray:
    """(moves, N): the moment's columns on every row, each move's own on its row."""
    from . import conductor_net as CN, gpu_routes as GR
    from .. import sections as SEC
    S, DEC = GR.struct(), CN.DEC
    out = np.zeros((len(cands), N), np.float32)
    st = S.get(m["key"])
    if st is None:
        return out
    a, p = _song(m["key"], st), m["pdec"]
    role = GR.role_at(st, p)
    if role in ROLES:
        out[:, C["now " + role]] = 1
    out[:, C["now " + SEC.kind_of(m["key"], role, p)]] = 1
    out[:, C["song has horde+"]], out[:, C["song has skirmish+"]], out[:, C["song has calm"]] = a["big"], a["hot"], a["calm"]
    out[:, C["at peak"]] = GR.at_peak(m["key"], p) and GR.at_peak(m["key"], p + 2.0)
    # since its last move of any kind, stem moves too (live: the director's clock; training: drawn, conductor_net.run)
    sw = DEC - float(m["cur"]["t0"]) if m["pre"] else 1e9
    out[:, C["since move"]] = min(40.0, max(0.0, min(sw, float(m.get("since_move", 1e9))))) / 40.0
    out[:, C["known"]], out[:, C["song has peak"]] = 1, a["peak"]
    npre = len(m["pre"])
    from . import tiers as TI
    out[:, TB:TE] = TI.moment_cols(m)
    out[:, C["intense part in"]] = _hot_in(st, p, float(m["cur"].get("rate", 1.0)))
    out[:, C["calm part in"]] = _calm_in(st, p, float(m["cur"].get("rate", 1.0)))
    for i, c in enumerate(cands):
        if i == 0 or c[0].endswith("stays)"):
            continue
        r, ct, segs = out[i], float(c[4]), c[1]
        if c[6] in ("layer", "insert"):                  # a piece of the song on top / a short insert of another part
            r[TB:TE] += TI.move_cols(c)
            on = _on(a, p + ct - DEC)
            r[C["starts on bar"]], r[C["lands on bar"]], r[C["lands after"]] = on, on, min(1.0, max(0.0, ct - DEC) / 16.0)
            if c[6] == "insert":
                to = c[0].rsplit(" ", 1)[-1]
                if to in ROLES:
                    r[C["lands " + to]] = 1
            continue
        if _SI.MUSIC_BACK and _SI.is_back(c):            # music back: neither a remix nor a blend - the points name it itself
            r[C["music back"]] = 1
            on = _on(a, p + (ct - DEC) * float(m["cur"].get("rate", 1.0)))
            r[C["starts on bar"]], r[C["lands on bar"]] = on, on
            continue
        if c[6] == "stem remix":
            r[C["stems"]] = 1
            # 2026-12-15 audit: rules that used to sit on top of the net, now training teachers only. "melody out" = the
            # micro-lull move (drums + bass carry on); "clash" = stem_room found the song already drops that part there
            g_ = (segs[-1].get("gains") or {})
            r[C["stems melody out"]] = min([v for _, v in g_.get("top") or [(0, 1.0)]]) < 0.5
            r[C["music out"]] = c[0].startswith("dj: music out")
            try:
                from . import stem_room as SRM
                r[C["stems clash"]] = bool(SRM.move_clash(m["key"], p, g_, DEC))
            except Exception:
                pass
            lay = (c[2].get("layers") or [{}])[0]
            t0, t1 = float(lay.get("t0", ct)), float(lay.get("t1", ct))
            r[C["starts on bar"]], r[C["lands on bar"]] = _on(a, p + t0 - DEC), _on(a, p + t1 - DEC)
            r[C["bars long"]] = min(4.0, (t1 - t0) / (a["bar"] or 2.0)) / 4.0
            continue
        key = c[5] or m["key"]
        land = next((s for s in reversed(segs[npre:]) if s.get("t1", 1e9) >= 1e3 and s["key"] == key), None)
        sb = S.get(key)
        if land is None or sb is None:
            continue
        b, rate = _song(key, sb), float(land.get("rate", 1.0))
        t = float(land["at"]) + (ct - float(land["t0"])) * rate
        r[C["song change" if c[6] in CN.SONG_CHANGE else "in-song"]] = 1
        if c[6] in CN.SONG_CHANGE:
            r[C["song played lately"]] = min(3, plays(m, key)) / 3.0
        t_sw = segs[npre]["t1"] if segs[npre].get("t1", 1e4) < 1e3 else ct
        r[C["starts on bar"]], r[C["lands on bar"]] = _on(a, p + float(t_sw) - DEC), _on(b, t)
        # 2026-12-15 audit: a blend's length (its start to where it lands), so "a fight gets a fast move" can see long blends
        # (it was only ever set for stem moves: every blend counted as fast)
        r[C["bars long"]] = min(4.0, max(0.0, float(ct) - float(t_sw)) / (a["bar"] or 2.0)) / 4.0
        to = GR.role_at(sb, t + 0.05)
        if to in ROLES:
            r[C["lands " + to]] = 1
        r[C["lands " + SEC.kind_of(key, GR.role_at(sb, t + 0.3), t + 0.3)]] = 1
        r[C["lands at peak"]] = GR.at_peak(key, t + 0.05)
        r[C["lands after"]] = min(1.0, max(0.0, ct - DEC) / 16.0)
        r[C["new song has horde+"]] = key != m["key"] and b["big"]
        r[C["music left"]] = min(1.0, max(0.0, sb["len"] - t) / 120.0)
    return out


FLAGS = ("boss", "horde", "fight", "lull", "up", "down", "may", "due", "ending", "song_s", "calls", "part_ends")
# 2026-12-19 user interview (docs/goals.md "How conflicts are settled"). Training only, opt-in: CONDUCTOR_GOALS_1219=1 adds
# these flags and swaps in POINTS_1219 below. Off, everything here is exactly as before.
GOALS = os.environ.get("CONDUCTOR_GOALS_1219", "0") == "1"
FLAGS_X = ("bar_s", "crowd8", "bigger", "foreseen")
CROWD_JUMP = 12.0                # 2026-12-19 user: a crowd change of 12+ near within 4 s is a moment (8 fired ~5.5/min)
PILE_S = 8.0                   # after an answer, smaller / equal moments are let go this long
NEXT_BAR_TOL = 0.3               # s: a move heard this late after the next bar line still answers on it
TIER_RANK = {"major": 3, "medium": 2, "minor": 1}


def _extra_flags(m: dict) -> list:
    """FLAGS_X for one moment: the playing song's bar (s); the crowd grew / shrank by 8+ near in the last 4 s; the moment now
    is bigger than the one the last answer (< PILE_S s ago) answered; a crowd is foreseen while it is still calm."""
    from . import conductor_net as CN, gpu_routes as GR
    from .decisions import TICK
    from .tiers import NOW_S, now_moment
    st = GR.struct().get(m["key"])
    bar = (_song(m["key"], st).get("bar") if st is not None else None) or 2.0
    g, d = m["game"], int(CN.DEC / TICK)
    c8 = 0.0
    if len(g) > d:
        w = g[max(0, d - int(4.0 / TICK)):d + 1, 10] * 30.0
        c8 = float(w[-1] - w.min() >= CROWD_JUMP or w.max() - w[-1] >= CROWD_JUMP)   # 2026-12-19 user: 12+, not 8
    mo = m.get("mo") or []
    sa = float(m.get("since_accent", 1e9))
    cur = now_moment(mo)
    bigger = 0.0
    if sa < PILE_S and cur is not None and cur[0] < sa:
        prev = [TIER_RANK.get(x[2], 0) for x in mo if sa <= x[0] <= sa + 4.0]
        bigger = float(TIER_RANK.get(cur[2], 0) > max(prev, default=0))
    seen = any(x[1] == "coming" and x[0] <= NOW_S for x in mo) and CN.past_level(m, 10.0) <= CN.LULL
    return [float(bar), c8, bigger, float(seen)]


# 2026-12-19 (plan B1, issue I1): "music out" is scored over its whole length. Training only, opt-in:
# CONDUCTOR_FB_REST_SPAN=1 adds FLAGS_R to every moment - what the recording holds over the bars each rest on offer would
# cover - and changes / adds the points in _CHANGED_REST / _NEW_REST. The teacher sees the future here and the net does not,
# so what it can learn is "rest only when it is clearly a lull" and "bring the music back as enemies arrive"; that is wanted.
# Nothing of this reaches `table` (the net's inputs).
REST_SPAN = os.environ.get("CONDUCTOR_FB_REST_SPAN", "0") == "1"
FLAGS_R = ("rest_hot0", "rest_hot1", "rest_hot2", "resting", "run_hot", "arrive_s")
HOT_NEAR = 8.0                   # enemies within 20 m from which a bar counts as "a crowd"
HOT_SHARE = 0.5                  # ... for this share of the bar; a boss or a major moment inside it always counts
HOT_HOLD_S = 1.0                 # "enemies arrive" = that many near, held this long (or a boss, or a major moment)
SPAN_STEP = 0.2                  # s between crowd samples
REST_BACK_S = 1.5                # the music-out move's own return ramp (conductor_net.dj_stems): part of its last bar
ARRIVE_MAX = 60.0                # how far ahead "enemies arrive" looks; nothing by then = 999
_FUT: dict = {}                  # recording -> {"st": [(t, near, boss)] per replayed stretch, "major": times of major moments}


def set_future(miss, timelines=None) -> None:
    """Training (conductor_net.run, before the moments are flagged): what each recording holds after a decision.
    miss: [(recording, rows)] as selftrain.missions gives them; timelines: {recording: tiers.timeline} (tests), else read."""
    from . import tiers as TI
    _FUT.clear()
    for name, rows in miss:
        t = np.array([r["t"] for r in rows], np.float64)
        if not len(t):
            continue
        near = np.array([float(r.get("foe20") or 0.0) for r in rows], np.float32)
        boss = np.array([r.get("game") == "boss" or r.get("dir") == "boss" for r in rows], bool)
        _FUT.setdefault(name, {"st": [], "major": np.zeros(0)})["st"].append((t, near, boss))
    for name, d in _FUT.items():
        tl = timelines.get(name, []) if timelines is not None else (TI.timeline(name) if TI.ON else [])
        d["major"] = np.array(sorted(float(x) for x, _, tier in tl if tier == "major"), np.float64)


def _rec_at(rec: str, t):
    """(near, boss, known) of a recording at game times t. Outside every replayed stretch: 0, False, False."""
    t = np.asarray(t, np.float64)
    near, boss, known = np.zeros(t.shape, np.float32), np.zeros(t.shape, bool), np.zeros(t.shape, bool)
    for ts, nr, bs in (_FUT.get(rec) or {}).get("st", ()):
        ok = (t >= ts[0]) & (t <= ts[-1])
        if ok.any():
            near[ok] = np.interp(t[ok], ts, nr)
            boss[ok] = bs[np.clip(np.searchsorted(ts, t[ok], side="right") - 1, 0, len(ts) - 1)]
            known |= ok
    return near, boss, known


def _load_future(rec: str) -> None:
    """One recording's replayed rows from selftrain's own cache, read only (nothing is replayed, nothing written): for
    callers outside a training run. A recording never replayed is known as "nobody near"."""
    import pickle
    from . import selftrain as ST, tiers as TI
    end = os.environ.get("CONDUCTOR_MISSION_END", "0") == "1"
    _FUT[rec] = {"st": [], "major": np.zeros(0)}
    for suf in ((".rows_end.pkl", ".rows.pkl") if end else (".rows.pkl", ".rows_end.pkl")):
        cp = os.path.join(ST.OUT, rec + suf)
        if os.path.exists(cp):
            with open(cp, "rb") as fh:
                rs = pickle.load(fh)[1]
            for rows in rs:
                t = np.array([r["t"] for r in rows], np.float64)
                if len(t):
                    _FUT[rec]["st"].append((t, np.array([float(r.get("foe20") or 0.0) for r in rows], np.float32),
                                            np.array([r.get("game") == "boss" or r.get("dir") == "boss" for r in rows], bool)))
            break
    try:
        tl = TI.timeline(rec) if TI.ON else []
    except OSError:
        tl = []
    _FUT[rec]["major"] = np.array(sorted(float(x) for x, _, tier in tl if tier == "major"), np.float64)


def arrival(rec: str, a: float, b: float):
    """The first game time in [a, b] of a recording at which enemies arrive: HOT_NEAR+ near held HOT_HOLD_S s, a boss, or
    a major moment. None = none there (or the recording's game is not known)."""
    if rec not in _FUT:
        _load_future(rec)
    t = np.arange(float(a), float(b) + SPAN_STEP, SPAN_STEP)
    near, boss, _ = _rec_at(rec, t)
    n = int(round(HOT_HOLD_S / SPAN_STEP))
    hit = boss.copy()
    held = np.convolve((near >= HOT_NEAR).astype(np.float32), np.ones(n, np.float32))[n - 1:] >= n - 1e-3
    hit[:len(held)] |= held
    k = np.flatnonzero(hit)
    first = float(t[k[0]]) if len(k) else None
    mj = _FUT[rec]["major"]
    i = int(np.searchsorted(mj, a)) if len(mj) else 0
    if len(mj) and i < len(mj) and mj[i] <= b:
        first = float(mj[i]) if first is None else min(first, float(mj[i]))
    return first


def _warp_of(m: dict):
    """(time warp r, shift in ticks, crowd scale) of a made-up copy (selftrain.augment); (1, 0, 1) for a real moment."""
    if not m.get("aug"):
        return 1.0, 0.0, 1.0
    if m.get("warp") is not None:
        return tuple(float(x) for x in m["warp"])
    import re
    q = re.search(r"\(made-up x([0-9.]+) crowd x([0-9.]+)\)", m.get("src", ""))
    return (float(q.group(1)), 0.0, float(q.group(2))) if q else (1.0, 0.0, 1.0)


def _ahead(m: dict, c):
    """(near, boss, game time) at clip times c (>= the decision) of one moment. A real moment: its recording. A made-up
    copy: its own strip while that lasts, then the recording it was made from, through the copy's time warp and crowd
    scale (as selftrain.augment built the strip). Where nothing is known: nobody near."""
    from . import conductor_net as CN
    from .decisions import TICK
    c = np.asarray(c, np.float64)
    rec, tg = m["src"].split("@")[0], float(m.get("tg", 0.0) or 0.0)
    r, sh, sc = _warp_of(m)
    gt = tg + (c - CN.DEC) / r - sh * TICK
    near, boss, known = _rec_at(rec, gt)
    near = np.minimum(near * sc, 45.0)
    g, T = m["game"], int(m.get("T", len(m["game"])))
    own = (c <= (T - 1) * TICK) if (m.get("aug") or not known.all()) else np.zeros(c.shape, bool)
    if own.any():                                         # the moment's own strip (what the net is shown of this game)
        k = np.clip(c[own] / TICK, 0, max(0, T - 1))
        lo = np.floor(k).astype(int)
        hi = np.minimum(lo + 1, max(0, T - 1))
        w = k - lo
        near[own] = (g[lo, 10] * (1 - w) + g[hi, 10] * w) * 30.0
        kn = np.rint(k).astype(int)
        boss[own] = (g[kn, 3] > 0.5) | (g[kn, 8] > 0.5)
    return near, boss, gt


def _grid(m: dict, span: float) -> dict:
    """What follows the decision of one moment, every SPAN_STEP s for `span` s: running counts of "a crowd near", "a boss"
    and "a major moment" (so any bar's share is two look-ups), and the samples themselves."""
    from . import conductor_net as CN
    n = int(np.ceil(span / SPAN_STEP)) + 1
    near, boss, gt = _ahead(m, CN.DEC + np.arange(n) * SPAN_STEP)
    hot, maj = near >= HOT_NEAR, np.zeros(n, bool)
    mj = (_FUT.get(m["src"].split("@")[0]) or {}).get("major")
    if mj is not None and len(mj):
        i = np.searchsorted(mj, gt)                       # the next major moment at or after each sample
        maj = (i < len(mj)) & (mj[np.clip(i, 0, len(mj) - 1)] < gt + (float(gt[1] - gt[0]) if n > 1 else SPAN_STEP))
    run = lambda x: np.concatenate([[0], np.cumsum(x)])
    return {"n": n, "hot": hot, "boss": boss, "maj": maj, "H": run(hot), "B": run(boss), "M": run(maj)}


def _bars_hot(G: dict, edges, dec: float) -> float:
    """Share of the bars between `edges` (clip times) that are hot: HOT_NEAR+ near for HOT_SHARE of the bar, a boss, or a
    major moment inside it."""
    if len(edges) < 2:
        return 0.0
    k = [int(round((e - dec) / SPAN_STEP)) for e in edges]
    hot = 0
    for i0, i1 in zip(k[:-1], k[1:]):
        i0 = min(max(i0, 0), G["n"] - 1)
        i1 = min(max(i1, i0 + 1), G["n"])
        hot += bool((G["H"][i1] - G["H"][i0]) / (i1 - i0) >= HOT_SHARE or G["B"][i1] > G["B"][i0] or G["M"][i1] > G["M"][i0])
    return hot / (len(k) - 1)


def _rest_edges(meta_k, p: float, L: int, dec: float) -> list:
    """Bar lines (clip times) of the L-bar music-out move at song position p, as conductor_net.dj_stems places it; its
    return ramp is part of the last bar."""
    db = np.asarray(meta_k["db"], float) if meta_k is not None and len(meta_k["db"]) else np.zeros(0)
    nxt = db[db >= p + 0.05]
    e = [dec + float(nxt[i]) - p for i in range(L + 1)] if len(nxt) > L else [dec + 0.5 + 2.0 * i for i in range(L + 1)]
    e[-1] += REST_BACK_S
    return e


def _rest_flags(m: dict) -> list:
    """FLAGS_R for one moment: the hot share of the bars each music-out move on offer would cover (4, 8, 16 bars);
    whether a music-out move of its own is running at the decision (the state, nn/state_in.py), and the hot share of the
    bars it still covers; seconds until enemies arrive (999 = not within ARRIVE_MAX s)."""
    from . import conductor_net as CN
    DEC = CN.DEC
    meta_k, p = CN._meta().get(m["key"]), float(m["pdec"])
    edges = [_rest_edges(meta_k, p, L, DEC) for L in CN.REST_BARS[:3]]
    run = next((r for r in m.get("runs") or () if r[0] == "rest" and r[1] <= DEC + 1e-6 < r[2]), None)
    if run is not None:                                   # the bars its running music-out move still covers
        end = float(run[2])
        db = np.asarray(meta_k["db"], float) if meta_k is not None and len(meta_k["db"]) else np.zeros(0)
        rate = float(m["cur"].get("rate", 1.0))
        inner = [DEC + (float(x) - p) / rate for x in db[(db > p + 0.05) & (db < p + (end - DEC) * rate - 0.05)]]
        edges.append([DEC] + inner + [end + REST_BACK_S])
    G = _grid(m, max([ARRIVE_MAX + HOT_HOLD_S] + [e[-1] - DEC + SPAN_STEP for e in edges]))
    hot = [_bars_hot(G, e, DEC) for e in edges[:len(CN.REST_BARS[:3])]]
    hot += [0.0] * (3 - len(hot))
    run_hot = _bars_hot(G, edges[-1], DEC) if run is not None else 0.0
    n = int(round(HOT_HOLD_S / SPAN_STEP))
    arrive = G["boss"] | G["maj"]
    held = np.convolve(G["hot"].astype(np.float32), np.ones(n, np.float32))[n - 1:] >= n - 1e-3   # held from sample i on
    arrive[:len(held)] |= held
    k = np.flatnonzero(arrive[:int(round(ARRIVE_MAX / SPAN_STEP)) + 1])
    return hot + [float(run is not None), float(run_hot), float(k[0] * SPAN_STEP) if len(k) else 999.0]


def flags(m: dict) -> list:
    """What the game is doing at one moment (a made-up variant: its own game)."""
    from . import conductor_net as CN
    from .decisions import TICK
    g, d = m["game"], int(CN.DEC / TICK)
    boss = CN.boss_now(m)
    w = g[max(0, d - int(4.0 / TICK)):d]
    horde = not boss and len(w) > 0 and float(w[:, 10].mean()) * 30.0 >= 8.0
    fight = not boss and not horde and CN.fight_on(m)
    sh = CN.level_shift(m)
    kb = float(np.max(g[max(0, d - 5):d + 1, 12])) * 10.0 if len(g) > d else 0.0
    ln = (CN._meta().get(m["key"]) or {}).get("len", 1e9)
    out = [boss, horde, fight, CN.past_level(m, 10.0) <= CN.LULL, sh >= CN.SURGE or kb >= 8.0, sh <= -CN.SURGE, CN.may_change(m),
           CN.song_due(m), m["pdec"] > ln - END_S, m.get("song_s", 0.0), CN.move_belongs(m), CN.part_ends(m)]
    out = out + _extra_flags(m) if GOALS else out
    return out + _rest_flags(m) if REST_SPAN else out


class _V:
    """Everything a point can ask about, as arrays: (n, 1) about the moment, (n, moves) about the moves."""
    def __init__(s, F, T):
        f = {k: F[:, i:i + 1] for i, k in enumerate(FLAGS)}
        s.boss, s.horde, s.fight, s.lull, s.up, s.down, s.may, s.ending = (f[k] > 0.5 for k in FLAGS[:7] + ("ending",))
        s.due, s.song_s = f["due"], f["song_s"]
        c = lambda n: T[..., C[n]] > 0.5
        s.change, s.inside, s.stems = c("song change"), c("in-song"), c("stems")
        s.music = s.change | s.inside
        s.lately = np.where(s.change, T[..., C["song played lately"]], 0.0)
        s.fresh = s.change & (s.lately < 0.1)
        s.keep = np.zeros_like(s.music)
        s.keep[:, 0] = True
        s.land = np.where(s.music, T[..., :6].argmax(-1), -1)
        s.land = np.where(T[..., :6].max(-1) > 0, s.land, np.where(s.music, 0, -1))
        s.now = T[:, :1, C["now explore"]:C["now explore"] + 6].argmax(-1)
        s.peak, s.at_peak = c("lands at peak"), c("at peak")[:, :1]
        s.to = {p: c("lands " + p) & s.music for p in PLACES}
        s.hot = c("now hot")[:, :1]
        s.has_calm = c("song has calm")[:, :1]
        s.starts, s.lands, s.bars = c("starts on bar"), c("lands on bar"), T[..., C["bars long"]] * 4
        s.left = T[..., C["music left"]] * 120
        s.since = T[:, :1, C["since move"]] * 40
        s.after = T[..., C["lands after"]] * 16
        s.new_big = c("new song has horde+")
        s.calls, s.part_ends = f["calls"] > 0.5, f["part_ends"] > 0.5
        s.wrong = s.boss & ~s.at_peak | s.horde & (s.now < HORDE) | s.fight & (s.now < SKIRMISH)     # the part playing doesn't fit
        # 2026-12-14 user: the right intensity for the moment; from this song if it has it, from another only if it hasn't -
        # or when this one is near / past its length (0 until 45 s before it, 1 from there on)
        s.late = np.clip((s.due + 45.0) / 45.0, 0, 1)
        has = lambda n: T[:, :1, C[n]] > 0.5
        s.calm_now = s.lull & ~s.boss & ~s.horde & ~s.fight
        s.need = s.boss | s.horde | s.fight | s.calm_now
        s.right = s.music & np.where(s.boss, s.peak, np.where(s.horde, s.land >= HORDE, np.where(s.fight, s.land >= SKIRMISH,
                                     np.where(s.calm_now, s.land < SKIRMISH, True))))
        s.has = np.where(s.boss, has("song has peak"), np.where(s.horde, has("song has horde+"),
                np.where(s.fight, has("song has skirmish+"), np.where(s.calm_now & (s.song_s >= 45), s.has_calm, True))))
        s.in_win = s.inside * (1.0 - 0.6 * s.late)            # what the right part is worth from this song / from another one
        s.swap = s.change * np.where(s.has, s.late, 1.0)
        hi = T[:, :1, C["intense part in"]]
        s.hot_in = np.where(hi > 0, (1.0 - hi) * HOT_S, 1e9)  # seconds until the song itself turns intense
        ci = T[:, :1, C["calm part in"]]
        s.calm_in = np.where(ci > 0, (1.0 - ci) * HOT_S, 1e9) # seconds until the song itself turns calm
        s.fight_on = s.boss | s.horde | s.fight
        s.reason = s.up | s.down | s.calls | s.part_ends | s.ending | s.wrong | (s.late > 0.25) | (s.since >= 35) | (s.hot_in <= 20) | (s.calm_in <= 20) & s.fight_on
        s.idle = s.keep | s.stems                        # the music itself goes on as it is
        # 2026-12-14 event tiers (nn/tiers.py): the moment to answer now, and the quick moves
        s.layer, s.insert = c("layer"), c("insert")
        s.mout, s.clash, s.rest = c("stems melody out"), c("stems clash"), c("music out")
        s.accent = s.layer | s.insert
        mc = lambda n: T[:, :1, C[n]] > 0.5
        s.m_major, s.m_medium, s.m_minor = mc("moment major"), mc("moment medium"), mc("moment minor")
        s.m_any = s.m_major | s.m_medium | s.m_minor
        s.since_acc = T[:, :1, C["since accent"]] * 120
        s.g = {g: mc("moment " + g) for g in ("big", "hurt", "blast", "elites", "coming", "cleared", "small")}
        s.lk = {k: c("layer " + k) for k in ("hit", "big hit", "fill", "riser", "hook", "stinger")}
        il = np.where(s.insert, T[..., :6].argmax(-1), -1)
        s.ins_hot, s.ins_calm = s.insert & (il >= SKIRMISH), s.insert & (il >= 0) & (il < SKIRMISH)
        g, k = s.g, s.lk
        s.quiet = ~s.boss & ~s.horde & ~s.fight & ~s.up & ~s.g["coming"] & ~s.g["big"]
        s.fits = (g["coming"] & k["riser"] | g["elites"] & (k["fill"] | k["hit"]) | g["big"] & (k["big hit"] | s.ins_hot)
                  | g["blast"] & (k["big hit"] | k["hit"]) | g["hurt"] & (k["big hit"] | k["stinger"] | s.ins_calm)
                  | g["cleared"] & (s.ins_calm | k["hook"]) | g["small"] & (k["hit"] | k["hook"]))
        # 2026-12-19 (CONDUCTOR_GOALS_1219): the extra flags, when the moments were flagged with them
        # ... the flag widths are 12, 16 (+ FLAGS_X), 18 (+ FLAGS_R) or 22 (+ both): each list is known by the width
        nb_, nx_, nr_ = len(FLAGS), len(FLAGS_X), len(FLAGS_R)
        s.goals = F.shape[1] in (nb_ + nx_, nb_ + nx_ + nr_)
        s.rest_span = F.shape[1] in (nb_ + nr_, nb_ + nx_ + nr_)
        if s.goals:
            x = {k: F[:, len(FLAGS) + i:len(FLAGS) + i + 1] for i, k in enumerate(FLAGS_X)}
            s.bar_s = np.where(x["bar_s"] > 0, x["bar_s"], 2.0)
            s.crowd8, s.bigger, s.foreseen = x["crowd8"] > 0.5, x["bigger"] > 0.5, (x["foreseen"] > 0.5) & ~s.fight_on & ~s.boss
        else:
            z_ = np.zeros_like(s.boss)
            s.bar_s, s.crowd8, s.bigger, s.foreseen = np.full(s.boss.shape, 2.0, np.float32), z_, z_, z_
        s.first = s.m_major & g["big"] & ~s.boss            # the first horde after a calm stretch, now
        s.fh = s.first | s.foreseen                          # ... or foreseen: build, then drop
        s.in_bar = s.after <= s.bar_s + NEXT_BAR_TOL         # heard by the next bar line, however long the bar
        s.short_remix = s.stems & ~s.rest & (s.bars <= 2.0) & s.starts & s.lands
        s.long_down = s.stems & ~s.rest & (s.bars > 2.0)
        s.answer_ok = (s.since_acc >= PILE_S) | s.bigger    # pile-up: a second answer within 8 s only to a bigger moment
        s.build_move = k["riser"] | s.insert & (il == 2) | s.inside & (s.land == 2)
        s.drop_move = s.music & (s.land >= HORDE) & s.in_bar | k["big hit"] | s.ins_hot
        # 2026-12-19 (CONDUCTOR_FB_REST_SPAN): what the bars a music-out move covers hold; the music-back move
        s.back = c("music back") if "music back" in C else np.zeros_like(s.music)
        if s.rest_span:
            R = F[:, F.shape[1] - nr_:]
            s.rest_hot = np.take_along_axis(R[:, :3], np.clip(np.cumsum(s.rest, 1) - 1, 0, 2), 1) * s.rest   # the k-th rest row: its bars
            s.resting, s.run_hot, s.arrive_s = R[:, 3:4] > 0.5, R[:, 4:5], R[:, 5:6]
        else:
            s.rest_hot = np.zeros(s.music.shape, np.float32)
            s.resting, s.run_hot = np.zeros_like(s.boss), np.zeros(s.boss.shape, np.float32)
            s.arrive_s = np.full(s.boss.shape, 999.0, np.float32)
        s.soon = s.arrive_s <= 2.0 * s.bar_s                 # enemies arrive within 2 bars


# name, what the user said; fn(v) -> (when it applies (n, 1), wins, loses), weights. Wins / loses are yes / no or 0..1 (how much);
# the exam counts from 0.5 up. Weight 0: only examined, learned elsewhere.
POINTS = [
    ("horde needs horde / peak parts", "2026-12-13: skirmish parts 'absolutely should not be used for hordes or fights'; such a song may be left",
     lambda v: (v.horde, v.right * (v.in_win + v.swap) * (v.now < HORDE), v.music & (v.land < HORDE) | v.idle & (v.now < HORDE)), 2.0, 2.0),
    ("boss gets a peak, all stems in", "2026-12-12: 'not moving to the boss music or peak part when the boss shows up'",
     lambda v: (v.boss, v.right * (v.in_win + v.swap) * ~v.at_peak, v.music & ~v.peak | v.stems | v.keep & ~v.at_peak), 2.5, 4.0),   # 2026-12-15: lose 2.5 -> 4, pass 17 took the melody out at a boss
    ("a fight never lands on a calm part", "2026-12-12: builds and loops 'during lulls, not during the height of a fight'",
     lambda v: (v.fight, v.right * (v.in_win + v.swap) * (v.now < SKIRMISH), v.music & (v.land < SKIRMISH)), 1.5, 1.5),
    ("never from a peak straight to calm", "2026-12-13: 'you want to go from a peak to a bridge or a breakdown'",
     lambda v: (v.hot & ~v.boss & ~v.horde, v.down & v.to["bridge"], v.to["calm"]), 1.5, 2.0),
    ("moves and ducks follow the bar", "2026-12-13: no ducking 'when it's not within the span of a bar'",
     lambda v: (np.ones_like(v.boss), np.zeros_like(v.music), v.stems & (~v.starts | ~v.lands | (v.bars < 0.9)) |
                v.music & ~v.starts | v.inside & ~v.lands), 0.0, 1.5),
    ("another song only when this one has nothing that fits, or is due", "2026-12-14: 'if it can switch within the same song ... it "
     "should get rewarded more than swapping to another song. Unless the current song has nothing that's the right intensity'; "
     "2026-12-10: one song plays about its own length; 2026-12-15: 'the song should not outstay its original length ... but it's "
     "too short still' (pass 16 left 4 of 12 songs at 35-70 % of their length)",
     lambda v: (v.has & (v.late < 1), np.zeros_like(v.music), v.change * (1.0 - v.late) * np.where(v.ending, 0.6, 1.0)), 0.0, 6.0),
    ("a lull gets calm music", "2026-12-12: a song without the music type the situation needs may be left",
     lambda v: (v.lull & (v.song_s >= 45) & ~v.has_calm & ~v.boss, v.change & (v.land < SKIRMISH), np.zeros_like(v.music)), 1.5, 0.0),
    ("no flurry of moves", "2026-12-11: 'the volume adjustments are nuts'; 2026-12-12: 'very sudden'",
     lambda v: ((v.since < 8) & ~v.wrong & ~v.ending, v.keep, v.music | v.stems), 1.0, 3.0),
    ("leaves the music alone without a reason", "2026-12-13: with the threshold and the cooldown gone it moved at 96 % of decisions; "
     "a reason = the crowd changes, a part ends, the part doesn't fit, the song is due", lambda v: (~v.reason, v.keep, v.music | v.stems), 1.0, 3.0),
    ("the music never runs out", "leave the end of a song in time", lambda v: (v.ending, v.music & (v.left >= 45), v.idle), 2.0, 3.0),
    ("the whole playlist gets played: a song not heard lately over one played again and again", "2026-12-14: 'I feel like half "
     "the songs from my playlists do not play' (today 78 song starts: half went to 12 of 50 songs, 14 never played) - "
     "user: yes, train it",
     # 2026-12-15: only when a new song is due anyway (or this one has nothing that fits) - never a reason to leave early
     lambda v: (v.fresh.any(-1, keepdims=True) & (v.lately > 0.1).any(-1, keepdims=True) & ((v.late > 0) | ~v.has),
                v.fresh & v.right, v.lately), 1.2, 3.0),   # 2026-12-15 audit: the live "never one of the last 10" filter is gone
    ("a song near or past its length is left", "2026-12-14: 'near to or exceeded the maximum length ... it should be rewarded more for "
     "changing songs to hit the appropriate level, because otherwise it would overstay'",
     lambda v: (v.late > 0, v.change * v.right * v.late, np.maximum(v.change & ~v.right, ~v.change * np.clip(v.due / 45.0, 0, 1))), 3.0, 2.5),
    ("with enemies around, a new song has a horde part", "2026-12-14: pass 14 went to songs without one and had to leave them again after "
     "6-17 s; 2026-12-13: songs that only have skirmish parts 'absolutely should not be used for hordes or fights'",
     lambda v: (v.boss | v.horde | v.fight | v.up, np.zeros_like(v.music), v.change & ~v.new_big), 0.0, 1.5),
    ("a major moment gets a real move", "2026-12-14: first horde after calm, horde cleared back to calm, a boss: 'they are the ones that can "
     "use longer blends or changing songs and anything else'", lambda v: (v.m_major, v.music, v.idle), 1.5, 1.5),
    ("a medium moment gets a quick insert or layer", "2026-12-14: grabbed, mutant charge, burster, down, elites, new special - within "
     "2 s, a short insert or a layer, not a long blend or a song change",
     # 2026-12-16 user: deep in a horde 'sometimes it's not even moves it's just remix' - a short stem remix or a short
     # in-song move answers it as well as a layer does
     lambda v: (v.m_medium & (v.since_acc >= 8), v.accent & (v.after <= 2.5) | v.stems & ~v.rest & (v.bars <= 2.0) & v.fight_on
                | v.inside & (v.bars <= 1.0) & (v.after <= 4.0),
                (v.change | v.music & (v.after > 6)) & ~v.wrong | v.keep), 2.0, 1.5),
    ("a minor moment: no hit of its own, never a song change", "2026-12-14: 'it doesn't need to happen every second or 2 seconds. "
     "It needs to be not too verbose'; 2026-12-15: 'it shouldn't happen every moment but just moments big enough' (pass 16 hit every "
     "2.4 s: a third with no moment, a third on minor ones)",
     lambda v: (v.m_minor & ~v.m_medium & ~v.m_major, v.keep | v.stems,
                (v.change | v.inside & (v.after > 6)) & ~v.wrong & (v.late < 0.5) | v.accent), 1.0, 3.0),
    ("no layers or inserts without a moment", "2026-12-14: not too verbose; 2026-12-15: pass 16 still hit with no moment ~4 times a minute",
     lambda v: (~v.m_any, np.zeros_like(v.music), v.accent), 0.0, 5.0),
    ("a fight gets a fast move, not a long blend", "2026-12-15 user on the 19:58 mission: 'it not reacting at all quick enough "
     "to gameplay ... when it does, it just sounds like it's tripping over itself'. 8-bar AI blends (~14 s) kept the net busy "
     "while the fight changed under it; in a fight or when a crowd arrives the move lands within 2 bars",
     # 2026-12-16 user: short changes are for deep in the horde and in-song only; song changes are the larger change (next point)
     lambda v: (v.fight_on | v.up, v.inside & v.right & (v.bars <= 2.0), v.inside & (v.bars >= 3.5)), 2.0, 3.0),
    ("a larger change gets a long blend", "2026-12-16 user: 'long transitions are fine ... we do long ones always when doing "
     "larger changes like song changes or going from high intensity to slow' - never a punch or a 1-bar fade there",
     lambda v: (np.ones_like(v.boss), (v.change | v.inside & v.hot & (v.land >= 0) & (v.land < SKIRMISH)) & (v.bars >= 2.0),
                (v.change | v.inside & v.hot & (v.land >= 0) & (v.land < SKIRMISH)) & (v.bars < 1.5)), 1.5, 3.0),
    ("deep in a horde it stays in the song", "2026-12-16 user: 'when you're deep in the horde and it needs to react it's "
     "in-song only' - no song change with a horde or a boss on, unless the song is at its end or has no part for it",
     lambda v: ((v.horde | v.boss) & v.has & ~v.ending, v.inside & v.right & (v.bars <= 2.0) | v.stems & ~v.rest & (v.bars <= 2.0) & v.m_any,
                v.change * (1.0 - v.late)), 1.0, 4.0),
    ("no remix without a genuine moment", "2026-12-16 user: 'we don't want the remix to destroy the song ... react to meaningful "
     "events which are sparse enough'; 2026-12-15: the constant stem riding 'sounds like filtering' - a stem move answers a "
     "moment (or a cleared crowd), and between moments the song plays whole",
     lambda v: (~v.m_any, v.keep, v.stems & ~v.rest), 0.5, 4.0),
    ("no layer on top of the last one", "2026-12-14: never within 8 s of another answer; 2026-12-15: 'we're getting hits way too "
     "often' - pass 17 live hit 8.8 times a minute, over half of them the same moment again 2 s later (its keep score fell to -6 "
     "whenever a moment was fresh, so a second hit won). One answer per moment: after it, the music just plays",
     lambda v: (v.since_acc < 8, v.keep | v.stems, v.accent), 2.0, 6.0),
    ("the right piece for the moment", "2026-12-14: riser when a crowd is coming, a fill for elites, big hits for a crowd or a blast, a "
     "breakdown when grabbed or cleared; 2026-12-15 audit: these were reflex.py's hand-written answers (crowd -> big hit, "
     "coming -> riser, grabbed/down -> thin out or stinger, cleared -> bridge) - now only rewards, and a wrong piece loses",
     lambda v: (v.m_any, v.fits, v.accent & ~v.fits), 1.5, 1.0),
    ("a cleared crowd gets a breather: melody out, drums and bass carry on", "2026-12-03 micro-lulls ('react to the micro "
     "moments' in a horde), an app rule until the 2026-12-15 audit: you cut the crowd down and the next wave isn't close yet "
     "-> the melody goes, the rhythm carries on; never when the next wave is already coming",
     lambda v: (v.g["cleared"] & ~v.boss, v.stems & v.mout & ~v.g["coming"], v.stems & v.mout & (v.g["coming"] | v.horde)), 1.5, 1.5),
    ("a long calm stretch with nobody near may rest", "2026-12-01 user: 'it's relentless' - the game's own score is silent half "
     "a mission; the app's silent rests (a rule until the 2026-12-15 audit) are now the net's 'music out' move: right in a calm "
     "lull with nothing coming, wrong whenever there's a fight, a crowd, a boss or a big moment",
     lambda v: (v.rest.any(-1, keepdims=True), v.rest & v.lull & v.quiet & ~v.m_any,
                v.rest & (v.fight_on | v.up | v.m_major | v.m_medium | ~v.lull)), 1.0, 4.0),
    ("no stem cut where the song drops that part itself", "2026-12-12 user: 'no cut where the song is ducking its own stems' "
     "(stem_room), a live override until the 2026-12-15 audit", lambda v: (v.stems, np.zeros_like(v.music), v.stems & v.clash), 0.0, 3.0),
    ("a calm stretch doesn't run into the song's intense part", "2026-12-14: 'the song will transition into a part which is not calm ... "
     "you end up with like a bar worth of not calm music and then just blending back to calm. It should anticipate ... and change before "
     "it, or seamlessly loop'", lambda v: (v.quiet & (v.hot_in <= 20), v.music & (v.land >= 0) & (v.land < SKIRMISH) & (v.after <= v.hot_in),
                                          np.maximum((v.idle | v.accent) & (v.hot_in <= 12), v.music & ((v.after > v.hot_in) | (v.land >= SKIRMISH)))), 3.5, 4.0),
    ("a fight doesn't run into the song's calm part", "2026-12-15 user: 'I'm sure this is the same for the horde parts going to calm "
     "when they should stay in the horde' - with a fight on, leave for an intense part (this song's or another's) before the calm one",
     lambda v: (v.fight_on & (v.calm_in <= 20), v.right & v.music & (v.land >= SKIRMISH) & (v.after <= v.calm_in),
                np.maximum((v.idle | v.accent) & (v.calm_in <= 12), v.music & ((v.after > v.calm_in) | (v.land < SKIRMISH)))), 3.5, 4.0),
    ("gets there soon", "2026-12-14: 'how come we're not reacting within 2 seconds' - most blends only land after 9-16 s and nothing "
     "else can start until then", lambda v: (v.wrong | v.up, np.zeros_like(v.music), v.music * np.clip((v.after - 6.0) / 10.0, 0, 1)), 0.0, 1.0),
]


# 2026-12-19 user interview (docs/goals.md "How conflicts are settled"): the points as the goals now read. CONDUCTOR_GOALS_1219=1
# only (training). Same names where a point changes (micro runs' CONDUCTOR_FB_X and the stake list still find them), new ones
# appended. Each change says which decision it carries out.
_CHANGED_1219 = {
    # crowd +/-8 is a medium moment; answered by the next bar line (not 2 s); a short bar-locked remix answers it anywhere;
    # pile-ups: a second answer within 8 s only to a bigger moment
    "a medium moment gets a quick insert or layer": lambda v: (
        (v.m_medium | v.crowd8) & v.answer_ok,
        v.accent & v.in_bar | v.short_remix | v.inside & (v.bars <= 1.0) & (v.after <= np.maximum(4.0, v.bar_s + NEXT_BAR_TOL)),
        (v.change | v.music & (v.after > 6)) & ~v.wrong | v.keep),
    "a major moment gets a real move": lambda v: (v.m_major & v.answer_ok, v.music | v.drop_move, v.idle & ~v.drop_move),
    # build, then drop: the first horde after calm (or one foreseen) is not "a fight" asking for a fast move ...
    "a fight gets a fast move, not a long blend": lambda v: (
        (v.fight_on | v.up) & ~v.fh, v.inside & v.right & (v.bars <= 2.0), v.inside & (v.bars >= 3.5)),
    # ... nor "a larger change" asking for a long blend: the drop may be quick
    "a larger change gets a long blend": lambda v: (
        ~v.fh, (v.change | v.inside & v.hot & (v.land >= 0) & (v.land < SKIRMISH)) & (v.bars >= 2.0),
        (v.change | v.inside & v.hot & (v.land >= 0) & (v.land < SKIRMISH)) & (v.bars < 1.5)),
    # one answer per moment: a second within 8 s loses (a remix too) unless its moment is bigger
    "no layer on top of the last one": lambda v: (
        (v.since_acc < PILE_S) & ~v.bigger, v.keep, v.accent | v.stems & ~v.rest),
    # a crowd +/-8 is a genuine moment for a remix
    "no remix without a genuine moment": lambda v: (~(v.m_any | v.crowd8), v.keep, v.stems & ~v.rest),
    # melody out for 2 bars or less is a remix, not "calm in a crowd"; longer still loses
    "a cleared crowd gets a breather: melody out, drums and bass carry on": lambda v: (
        v.g["cleared"] & ~v.boss, v.stems & v.mout & ~v.g["coming"], v.stems & v.mout & (v.g["coming"] | v.horde) & (v.bars > 2.0)),
    # boss: short remixes at boss intensity are allowed; never calm, never longer than 2 bars down, never off the bar
    "boss gets a peak, all stems in": lambda v: (
        v.boss, v.right * (v.in_win + v.swap) * ~v.at_peak,
        v.music & ~v.peak | v.stems & (v.rest | (v.bars > 2.0) | ~v.starts | ~v.lands) | v.keep & ~v.at_peak | v.ins_calm),
    "deep in a horde it stays in the song": lambda v: (
        (v.horde | v.boss) & v.has & ~v.ending,
        v.inside & v.right & (v.bars <= 2.0) | v.short_remix & (v.m_any | v.crowd8), v.change * (1.0 - v.late)),
    # a build for a foreseen horde lands later on purpose
    "gets there soon": lambda v: ((v.wrong | v.up) & ~v.foreseen, np.zeros_like(v.music),
                                  v.music * np.clip((v.after - 6.0) / 10.0, 0, 1)),
}
_NEW_1219 = [
    ("a first horde after calm: build, then drop", "2026-12-19 user: 'build, then drop'; unforeseen: 'straight to a drop' - start "
     "the build as the horde is foreseen so the drop lands as it hits; if it wasn't seen coming, an intense part on the next bar",
     lambda v: (v.foreseen | v.first,
                np.where(v.first, v.drop_move, v.build_move),
                np.where(v.first, v.idle & ~v.drop_move | v.music & (v.land >= 0) & (v.land < SKIRMISH) | v.music & ~v.in_bar & (v.after > 4.0),
                         v.music & (v.land >= 0) & (v.land < 2))), 2.0, 2.0),
    ("a crowd +/-8 gets a short remix", "2026-12-19 user: a crowd growing or shrinking by 8+ is a moment; 'remix is a good answer' - "
     "anything may go down (melody out in a crowd too) for up to 2 bars, on the bar; longer turn-downs in a crowd lose",
     lambda v: (v.crowd8 & ~v.boss & v.answer_ok, v.short_remix | v.accent & v.in_bar,
                v.long_down | v.stems & ~v.rest & (~v.starts | ~v.lands)), 1.5, 2.0),
    ("a boss may remix briefly, at boss intensity", "2026-12-19 user: 'hits/risers on top, remixing in drops and builds and "
     "supplementing with drops in the stems to make those blends work' - never calm, never longer than 2 bars down",
     lambda v: (v.boss & (v.m_major | v.m_medium | v.crowd8) & v.answer_ok,
                v.lk["hit"] | v.lk["big hit"] | v.lk["riser"] | v.ins_hot | v.short_remix & ~v.mout,
                v.ins_calm | v.long_down | v.rest | v.stems & v.mout & (v.bars > 2.0)), 1.0, 3.0),
]
POINTS_1219 = [(nm, why, _CHANGED_1219.get(nm, fn), w, l) for nm, why, fn, w, l in POINTS] + _NEW_1219


# 2026-12-19 (plan B1 / B2, user decision 1: "long silence is fine in a real lull, as long as it stays a lull. The music
# must come back when enemies arrive"). CONDUCTOR_FB_REST_SPAN=1 only (training); laid over whichever list is in force.
_CHANGED_REST = {
    # a rest wins only when none of its bars is hot; a hot bar costs half the loss at once and the rest in proportion.
    # A rest that starts wrong (a fight, a crowd, a moment, no lull) loses as before.
    "a long calm stretch with nobody near may rest": lambda v: (
        v.rest.any(-1, keepdims=True), v.rest & v.lull & v.quiet & ~v.m_any & (v.rest_hot == 0),
        v.rest * np.where(v.fight_on | v.up | v.m_major | v.m_medium | ~v.lull, 1.0,
                          np.where(v.rest_hot > 0, 0.5 + 0.5 * v.rest_hot, 0.0))),
}
_NEW_REST = [
    ("the music comes back when enemies arrive", "2026-12-19 user: 'long silence is fine in a real lull, as long as it stays a "
     "lull. The music must come back when enemies arrive' - while its music-out move runs: music back on the next bar wins "
     "as enemies arrive within 2 bars, staying out wins while the rest of it stays a lull; staying out as they arrive "
     "loses, and so (half) does breaking a silence that would have stayed a lull",
     lambda v: (v.resting, v.back & v.soon | v.keep & (v.run_hot == 0) & ~v.soon,
                np.maximum((v.keep & v.soon) * 1.0, (v.back & ~v.soon & (v.run_hot == 0)) * 0.5)), 2.0, 3.0),
    ("no silence into a crowd", "2026-12-19 (examined only, weight 0; learned through the two points above): how often it "
     "starts a music-out move over a bar with a crowd in it, or stays out while one is on its way into the silence",
     lambda v: (v.rest.any(-1, keepdims=True) | v.resting, np.zeros_like(v.music),
                v.rest & (v.rest_hot > 0) | v.keep & v.resting & (v.run_hot > 0)), 0.0,
     # 2026-12-20 pass 22 r1: on the net's own rollouts the teachers still stayed silent into a crowd 66 times (the exam's
     # zero line) and no weight could move it, being 0 here; CONDUCTOR_FB_CROWD_L gives it a loss (default 0 = as before)
     float(os.environ.get("CONDUCTOR_FB_CROWD_L", "0") or 0)),
]
_LISTS: dict = {}


def active_points(v=None) -> list:
    """The points in force: POINTS_1219 when the moments carry the 2026-12-19 flags (CONDUCTOR_GOALS_1219=1), else POINTS;
    with the rest-span flags on them (CONDUCTOR_FB_REST_SPAN=1) the music-out point is the whole-length one and the
    music-back points are added."""
    goals, span = (v.goals, v.rest_span) if v is not None else (GOALS, REST_SPAN)
    if not span:
        return POINTS_1219 if goals else POINTS
    if goals not in _LISTS:
        _LISTS[goals] = [(nm, why, _CHANGED_REST.get(nm, fn), w, l) for nm, why, fn, w, l in (POINTS_1219 if goals else POINTS)] + _NEW_REST
    return _LISTS[goals]


def score(F, T, empty, scale: float = 1.5):
    """(n moments, moves) to add to the teachers' scores, and how many moments each point is about."""
    S, n = np.zeros(T.shape[:2], np.float32), {}
    v = _V(F, T)
    # micro runs (2026-12-16): CONDUCTOR_FB_X="start of a point's name=multiplier;..." scales single points for one run
    fx = [x.split("=") for x in os.environ.get("CONDUCTOR_FB_X", "").split(";") if "=" in x]
    for nm, _, fn, w, l in active_points(v):
        when, win, lose = fn(v)
        for pre_, mul_ in fx:
            if nm.startswith(pre_.strip()):
                w, l = w * float(mul_), l * float(mul_)
        S += (when * win * ~empty).astype(np.float32) * np.float32(scale * w) - (when * lose * ~empty).astype(np.float32) * np.float32(scale * l)
        n[nm] = round(float(when.mean()), 3)
    # breaking off a song that has hardly begun is worse than leaving it a little early
    S -= (v.has & v.change & ~empty) * (np.clip((60.0 - v.song_s) / 60.0, 0, 1) * (1 - v.late)).astype(np.float32) * 2 * scale
    return S, n


def exam(F, T, empty, pick) -> dict:
    """{point: how often it comes up, how often the pick loses, how often it wins when a winning move was on offer}."""
    v, out, r = _V(F, T), {}, np.arange(len(pick))
    for nm, _, fn, _, _ in active_points(v):
        when, win, lose = fn(v)
        w, win, lose = when[:, 0], (np.asarray(win) >= 0.5) & ~empty, (np.asarray(lose) >= 0.5) & ~empty
        can = w & win.any(1)
        out[nm] = {"moments": int(w.sum()), "wrong": round(float(lose[r, pick][w].mean()), 3) if w.any() else None,
                   "right when it could": round(float(win[r, pick][can].mean()), 3) if can.any() else None}
    return out
