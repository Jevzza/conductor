"""Moment sets for the trainer (2026-12-01, user: "match telemetry with what we play - does it work for this event?").

A moment = a real point in a recorded mission (a lull after a fight, a rest starting / ending, enemies closing in,
a boss, an objective, a fight start), replayed through the real StateDirector so the song and position are what the
mod would have played. Each moment gets 2-4 alternative responses rendered as 30 s clips (10 s before the moment,
20 s after) plus a telemetry strip (JSON) the trainer page draws under the audio. Ratings are saved with kind
"moment" and never feed the blend taste model (see ab.moment_ratings for the "what to do here" data).

    python -m conductor.moments make [n] [playlist]      # render n moments into review/ab/moments.json
"""
from __future__ import annotations

import contextlib
import glob
import io
import json
import math
import os
import re
import random
import subprocess
import sys
import time

# 2026-12-05 user: making sets thrashed the CPU (one process at ~350 %). Background job: few threads, low priority.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
try:
    import psutil as _ps
    import conductor as _pkg
    if not getattr(_pkg, "LIVE_APP", False):             # 2026-12-12: the music app itself loads this file; it must not starve
        _ps.Process().nice(_ps.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
except Exception:
    pass

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REV = os.path.join(HERE, "review")
QUEUE = os.path.join(REV, "ab", "moments.json")
CLIPS = "ab/clips/moments"
from .strip import PRE_S, POST_S, STEP, _presence, _strip as _strip_of      # 2026-12-12: shared with the live net (ships)
FIGHTS = ("fight", "horde", "boss")
BOSS_NEAR = 25.0      # m: a boss moment is when it's this close (2026-12-05)
LULL_PEAK, LULL_LEFT = 15, 9   # micro-lull: peak within 20 m >= 15, now <= 9 (2026-12-05 ratings)


def _fight_ready(t):
    """Has a real fight part (Atoma Prime / Infinite Angels / Brushwood don't: 'too calm, wrong song' 2026-12-05)."""
    return not getattr(t, "chill", False) and _seg_of_role(t, ("skirmish", "horde", "peak"), 0.0) is not None
# the app's rest rules (app.py REST_*), mirrored so the replay knows when the music would be resting
REST_AFTER_CALM_S, REST_QUIET, REST_BACK, REST_START_MAX_S, REST_GAP_S, REST_OUT_S = 40.0, 0.15, 0.4, 60.0, 60.0, 5.0
PRESENCE_MIN_DB, PRESENCE_TONE = -5.0, 0.7


class _Player:
    """Position bookkeeping only (as the replay harness): which song is playing where."""
    def __init__(s):
        s.t, s.base, s.at, s.pend, s.due = None, 0.0, 0.0, None, 0.0

    def pos(s, now):
        return s.base + (now - s.at) if s.t is not None else None

    def step(s, now):
        if s.pend is not None:
            c, p = s.pend, s.pos(now)
            if s.t is None or (c.at is not None and p is not None and p >= c.at) or (c.at is None and now >= s.due):
                s.t, s.base, s.at, s.pend = c.track, c.start, now, None
                return c
        if s.t is not None and s.pos(now) > s.t.duration:
            s.base, s.at = 0.0, now
        return None

    def play(s, c, now):
        if c.action == "play":
            s.pend, s.due = c, now + (c.delay or 0)


_EV: dict = {}


def _events(path):
    """Parsed once per process (2026-12-06: each mission replay re-read the whole multi-GB recording)."""
    key = (path, os.path.getmtime(path))
    if key not in _EV:
        _EV.clear()                                  # keep one recording in memory
        _EV[key] = _events_read(path)
    return _EV[key]


def _events_read(path):
    from .events import GameEvent
    ev = []
    for line in open(path, encoding="utf-8", errors="replace"):
        e = GameEvent.from_line(line)
        if e and isinstance(e.data.get("t"), (int, float)):
            ev.append((float(e.data["t"]), e))
    ev.sort(key=lambda x: x[0])
    ev = _declock(ev)
    if os.environ.get("CONDUCTOR_MARKS", "0") == "1":    # training only: the kills the user's "hit" marks were made on, which
        from .nn import mark_reward as MR                  # old recordings never logged (nn/mark_reward.standins)
        add = [(t, GameEvent(kind="game", data=dict(d, t=t))) for t, d in MR.standins(path)]
        if add:
            ev = sorted(ev + add, key=lambda x: x[0])
    return ev


def _clock_step(t):
    """The step the mod's old "%.4g" clock moved in at game time t (4 significant figures): 1 s from 1000 s of
    uptime, 10 s from 10000 s. 0 = fine enough to leave alone."""
    return 0.0 if t < 1000 else 10.0 ** (math.floor(math.log10(t)) - 3)


def _declock(ev, force=False):
    """Recordings made before 2026-12-16 carry a rounded game clock (see _clock_step). The mod flushes its changed
    params every 0.5 s, and no param name repeats within one flush, so the flushes inside one clock step can be
    counted and every event put back at its flush: about +-0.25 s instead of +-0.5 s / +-5 s.
    Recordings with the fixed clock (any fractional time past 1000 s) are returned untouched."""
    if not force and any(t >= 1000 and t != int(t) for t, _ in ev):
        return ev
    out, i, n = [], 0, len(ev)
    while i < n:
        t0 = ev[i][0]
        j = i
        while j < n and ev[j][0] == t0:
            j += 1
        w = _clock_step(t0)
        if w <= 0:
            out.extend(ev[i:j])
        else:
            burst, seen, idx = 0, set(), []
            for _, e in ev[i:j]:
                if e.kind == "param":
                    nm = e.data.get("name")
                    if nm in seen:
                        burst, seen = burst + 1, set()
                    seen.add(nm)
                idx.append(burst)
            nb = max(burst + 1, int(round(w / 0.5)))
            out.extend((t0 - w / 2 + (b + 0.5) * w / nb, e) for b, (_, e) in zip(idx, ev[i:j]))
        i = j
    out.sort(key=lambda x: x[0])
    return out


def _missions(ev, end=None):
    """(start, end) game times of each stretch in a mission (music_game_state == mission), 5 min or longer.
    2026-12-18 user (mission end): with CONDUCTOR_MISSION_END=1 (or end=True) a stretch that ends in a victory runs on
    through the victory cutscene and the results screen (nn/mission_end.extend); same stretches, same order."""
    if end is None:
        end = os.environ.get("CONDUCTOR_MISSION_END", "0") == "1"
    if end:
        from .nn import mission_end as ME
        return ME.extend(_missions(ev, end=False), ev)
    out, cur, t0 = [], None, None
    for t, e in ev:
        if e.kind == "state" and e.data.get("group") == "music_game_state":
            v = e.data.get("value")
            if v == "mission" and cur != "mission":
                t0 = t
            elif v != "mission" and cur == "mission" and t0 is not None and t - t0 >= 300:
                out.append((t0, t))
            cur = v
    if cur == "mission" and t0 is not None and ev and ev[-1][0] - t0 >= 300:
        out.append((t0, ev[-1][0]))
    return out


def hub_spans(path, ev=None) -> list:
    """2026-12-18: the _missions stretches that are time on the ship (the hub reports music_game_state "mission" too:
    47 of 145 stretches were). A stretch is the hub when music_zone is "hub" where it starts. Indices of _missions are
    left as they are (marks files are keyed by them); training drops these by time (selftrain, CONDUCTOR_SKIP_HUB).
    Cached next to the replay caches, by the recording's modification time."""
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cache", "nn", "hub", os.path.basename(path) + ".hub.json")
    mt = os.path.getmtime(path)
    try:
        d = json.load(open(cache))
        if d.get("mtime") == mt:
            return [tuple(x) for x in d["hub"]]
    except (OSError, ValueError):
        pass
    if ev is None:
        ev = _events(path)
    zt = [(t, e.data.get("value")) for t, e in ev if e.kind == "state" and e.data.get("group") == "music_zone"]
    def zone_at(t):
        z = None
        for tt, v in zt:
            if tt > t + 1.0:
                break
            z = v
        return z
    out = [(a, b) for a, b in _missions(ev, end=False) if zone_at(a) == "hub"]
    try:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        json.dump({"mtime": mt, "hub": out}, open(cache, "w"))
    except OSError:
        pass
    return out


def replay(path, span, lib, prof):
    """Run one mission through the StateDirector. Returns the 0.2 s timeline, the changes it made and the voice lines."""
    from .profile import GameState
    from .states import StateDirector, state_of
    ev = [x for x in _events(path) if x[0] <= span[1]]
    d = StateDirector(lib, ratings=None)
    d._warm_next = lambda *a: None
    d._roster_maybe = lambda *a: None
    d.rng.seed(7)
    gs, p, k = GameState(prof), _Player(), 0
    now, rows, plays, switches, vo = span[0] - 1.0, [], [], [], []
    eased, rest = 1.0, {"on": False, "until": 0.0, "since": 0.0, "last_end": -1e9, "mission": False, "why": ""}
    from .arrival import Predictor
    pred, arr, nstep, afeat = Predictor(), None, 0, []
    inst = {"abil": 0, "elite": 0, "elite_breed": ""}
    with contextlib.redirect_stdout(io.StringIO()):
        while now < span[1]:
            while k < len(ev) and ev[k][0] <= now:
                t, e = ev[k]
                gs.apply(e, t)
                if e.kind == "game":            # 2026-12-05 window sets: instant events the music reacts to
                    if e.data.get("event") == "ability":
                        inst["abil"] += 1
                    elif e.data.get("event") == "enemy_near" and e.data.get("kind") in ("special", "elite")                             and float(e.data.get("dist", 999) or 999) <= 25:
                        inst["elite"] += 1
                        inst["elite_breed"] = str(e.data.get("breed", ""))
                if e.kind == "vo" and now >= span[0]:
                    vo.append({"t": t, "speaker": str(e.data.get("speaker", "")), "category": str(e.data.get("category", "")),
                               "line": str(e.data.get("line", ""))})
                k += 1
            sw = p.step(now)
            if sw is not None:
                switches.append(now)
            it = gs.intent(now)
            gst = state_of(it)
            pos = p.pos(now)
            if p.pend is None:
                try:
                    cue = d.tick(it, now, pos)
                except Exception:
                    cue = None
                if cue is not None:
                    plays.append({"t": now, "cue": cue, "state": d.state, "a": p.t, "pos": pos})
                    p.play(cue, now)
            raw = _presence(gs.states, gs.params)
            eased = raw if raw > eased else max(raw, eased - 0.02)
            # the app's rest (app.py rest_tick)
            st, event = d.state, gs.states.get("music_objective") not in (None, "None", "none")
            if gs.states.get("music_game_state") == "mission":
                if not rest["mission"]:
                    rest["mission"] = True
                    if st in (None, "calm") and not event and raw < REST_QUIET:
                        rest.update(on=True, until=now + REST_START_MAX_S, since=now, why="mission start")
                elif rest["on"]:
                    why = ("fight" if st in FIGHTS else "objective" if event else
                           "enemies" if ((st == "build" or eased >= REST_BACK) and now - rest["since"] >= 8
                                         and (p.t is None or _fight_ready(p.t))) else
                           "long enough" if now >= rest["until"] else None)
                    if why:
                        rest.update(on=False, last_end=now, why=why)
                elif (st == "calm" and not event and now - getattr(d, "state_since", now) >= REST_AFTER_CALM_S
                      and eased < REST_QUIET and now - rest["last_end"] >= REST_GAP_S):
                    rest.update(on=True, until=now + random.Random(int(now)).uniform(90, 120), since=now, why="calm, nobody near")
            g = gs.params.get
            nstep += 1
            if nstep % 2 == 0:                       # arrival model every 0.4 s (predicted in one batch below)
                v = pred.feat(now, gs.params)
                if v is not None:
                    afeat.append(v); arr = len(afeat) - 1
            rows.append({"arr": arr, "t": now, "game": gst, "dir": d.state, "track": p.t, "pos": pos, "p": raw, "pe": eased,
                         "foe20": float(g("foe_20", 0) or 0), "eta5": float(g("eta_5", 99) or 99),
                         "kills": float(g("kills_5s", 0) or 0), "inten": float(g("player_attack_intensity", 0) or 0),
                         "tens": float(g("tension", 0) or 0), "mon": float(g("mon_dist", 999) or 999),
                         "combat": gs.states.get("music_combat"), "obj": gs.states.get("music_objective"),
                         "rest": rest["on"], "rest_why": rest["why"],
                         "foe10": float(g("foe_10", 0) or 0), "near": float(g("foe_nearest", 999) or 999),
                         "tough": float(g("toughness", 100) or 0), "hp": float(g("player_health", 100) or 0),
                         "down": float(g("team_down", 0) or 0), "abil": inst["abil"], "elite": inst["elite"],
                         "elite_breed": inst["elite_breed"]})
            now += STEP
    if afeat:
        pr = pred.model.predict_proba(np.array(afeat))[:, 1]
        for r in rows:
            if r["arr"] is not None:
                r["arr"] = float(pr[r["arr"]])
    return rows, plays, switches, vo


def _find(rows, plays, switches):
    """Candidate moments: (kind, index into rows, extra)."""
    out = []
    for i in range(1, len(rows)):
        a, b = rows[i - 1], rows[i]
        if a["dir"] in FIGHTS and b["dir"] == "calm" and b["foe20"] < 5:
            out.append(("lull", i, {"from": a["dir"]}))
        # 2026-12-03 (user: we're picking the wrong moments): 16 of 55 sets were at moments with nobody within 20 m,
        # and doing nothing won those. A fight moment needs real enemies; the real arrival is a moment of its own.
        near = max(r["foe20"] for r in rows[max(0, i - 15):i + 16])
        if a["dir"] in (None, "calm", "build") and b["dir"] in ("fight", "horde") and near >= 3:
            out.append(("fight", i, {"to": b["dir"]}))
        if (a["foe20"] < 5 <= b["foe20"] and b["dir"] in (None, "calm", "build")
                and all(r["foe20"] < 3 for r in rows[max(0, i - 50):i - 5])):
            out.append(("fight", i, {"to": "fight", "arrival": True}))
        if a["dir"] != "boss" and b["dir"] == "boss":   # 2026-12-05: boss far away = "wrong moment"; wait till it's close
            j = next((j for j in range(i, min(len(rows), i + 200)) if rows[j]["mon"] <= BOSS_NEAR), None)
            if j is not None:
                out.append(("boss", j, {"waited": round(rows[j]["t"] - b["t"], 1)}))
        if a["obj"] in (None, "None", "none") and b["obj"] not in (None, "None", "none"):
            out.append(("objective", i, {"name": b["obj"]}))
        if not a["rest"] and b["rest"]:
            out.append(("rest_start", i, {"why": b["rest_why"]}))
        if a["rest"] and not b["rest"] and max(r["foe20"] for r in rows[i:i + 41]) >= 3:
            out.append(("rest_end", i, {"why": b["rest_why"], "quiet": b["t"] - _since(rows, i - 1)}))
        # approach: the arrival model (all the enemy telemetry) says 5+ enemies within 20 m in 2-8 s - and they came
        pa, pb = a.get("arr"), b.get("arr")
        if (pa is not None and pb is not None and pa < 0.8 <= pb and b["dir"] == "calm" and not b["rest"]
                and b["foe20"] < 3 and any(r["foe20"] >= 5 for r in rows[i:i + 50])
                and not any(r["dir"] in FIGHTS for r in rows[max(0, i - 100):i])):
            out.append(("approach", i, {"p": round(pb, 2)}))
    # 2026-12-03: mid-fight, the song heads into its own breakdown and the mod jumps back to a fight part (~30/h in a
    # real mission). Is that right, or should the breakdown play / another song take over? Your ears decide.
    from .song_roles import role_of
    t0 = rows[0]["t"] if rows else 0.0
    for pl in plays:
        c = pl["cue"]
        if not str(getattr(c, "reason", "")).startswith("st:next") or c.track is not pl["a"] or pl["state"] not in FIGHTS:
            continue
        A, pos = pl["a"], pl["pos"]
        if A is None or pos is None:
            continue
        seg = A.segment_at(pos)
        k = A.segments.index(seg)
        nxt = A.segments[k + 1] if k + 1 < len(A.segments) else None
        if nxt is None or role_of(nxt) not in ("explore", "bridge"):
            continue
        i = int(round((pl["t"] - t0) / STEP))
        if 0 < i < len(rows):
            out.append(("breakdown", i, {"next": role_of(nxt), "next_len": round(nxt.end - nxt.start, 1)}))
    # 2026-12-03 micro-lulls: the crowd within 20 m cut to <= 30 % of its 10 s peak (>= 8) with kills just made
    last_ml = -1e9
    for i in range(50, len(rows) - 1):
        b = rows[i]
        if b["dir"] not in ("fight", "horde") or b["t"] - last_ml < 30:
            continue
        pk = max(r["foe20"] for r in rows[i - 50:i])
        lo = min(LULL_LEFT, max(3, 0.3 * pk))           # 2026-12-05 ratings: 70->13 and 13->3 were wrong
        if pk >= LULL_PEAK and b["foe20"] <= lo and rows[i - 1]["foe20"] > lo and b.get("kills", 0) >= 3 and b["eta5"] > 5:
            j = next((j for j in range(i, min(len(rows), i + 125)) if rows[j]["foe20"] >= max(5, 0.5 * pk)
                      or rows[j]["eta5"] <= 3), min(len(rows) - 1, i + 125))
            out.append(("microlull", i, {"peak": pk, "back": round(rows[j]["t"] - b["t"], 1)}))
            last_ml = b["t"]
    # 2026-12-05 (user loved set 5A, stems following the action): 30 s of fighting where the crowd swings a lot
    last_sw = -1e9
    n = int(POST_S / STEP)
    for i in range(50, len(rows) - n - 1, 5):
        b = rows[i]
        if b["dir"] not in ("fight", "horde") or b["t"] - last_sw < 40:
            continue
        w = [r["foe20"] for r in rows[i:i + n]]
        if max(w) - min(w) >= 10 and min(w) <= 5 and all(r["dir"] in FIGHTS for r in rows[i:i + n]):
            out.append(("swing", i, {"hi": max(w), "lo": min(w)}))
            last_sw = b["t"]
    keep = []
    for kind, i, x in out:
        t = rows[i]["t"]
        if i < 60 or i + int(POST_S / STEP) + 5 >= len(rows):
            continue
        r0 = rows[i - int(PRE_S / STEP)]
        if r0["track"] is None or r0["track"] is not rows[i]["track"] or any(t - PRE_S - 0.5 <= s <= t for s in switches):
            continue                                     # one song, playing straight through the 10 s before
        keep.append((kind, i, x))
    return keep


def _since(rows, i):
    j = i
    while j > 0 and rows[j - 1]["rest"]:
        j -= 1
    return rows[j]["t"]


# ── audio ──
def _gain_curve(rows, i, n_samples, sr):
    """The app's enemy-driven level and high-cut over the clip (eased presence), per sample."""
    j0 = i - int(PRE_S / STEP)
    pe = np.array([rows[min(len(rows) - 1, j0 + j)]["pe"] for j in range(int((PRE_S + POST_S) / STEP) + 1)])
    x = np.linspace(0, len(pe) - 1, n_samples)
    p = np.interp(x, np.arange(len(pe)), pe)
    return (10 ** (PRESENCE_MIN_DB * (1 - p) / 20)).astype(np.float32), (PRESENCE_TONE * np.clip(1 - p / 0.5, 0, 1)).astype(np.float32)


def _finish(y, gain, wet, sr):
    from scipy.signal import butter, lfilter
    n = len(gain)
    y = y[:n] if len(y) >= n else np.vstack([y, np.zeros((n - len(y), 2), np.float32)])
    b, a = butter(2, 3200 / (sr / 2), "low")
    lp = np.stack([lfilter(b, a, y[:, c]) for c in range(2)], 1).astype(np.float32)
    y = (y + wet[:, None] * (lp - y)) * gain[:, None]
    return y


def _write(y, out_mp3, sr, route, seams):
    import soundfile as sf
    from . import routes
    z = max(1.0, float(np.abs(y).max()) / 0.95)
    y = y / z
    wav = out_mp3[:-4] + ".wav"
    sf.write(wav, y, sr)
    subprocess.run(["ffmpeg", "-v", "error", "-i", wav, "-b:a", "160k", "-y", out_mp3], check=True)
    os.remove(wav)
    routes._record(out_mp3, route, {"steps": route.get("steps") or []}, seams)


def _seg_of_role(track, roles, after_t, min_len=8.0, strongest=False):
    from .song_roles import role_of
    cur = track.segment_at(after_t)
    segs = [s for s in track.segments if role_of(s) in roles and s is not cur and s.length >= min_len]
    if not segs:
        return None
    if strongest:
        return max(segs, key=lambda s: s.energy)
    ahead = [s for s in segs if s.start > after_t]
    return (ahead or segs)[0]


def _move(by, A, posT, B, t_in, style, at=None):
    """A real join made by routes (the game's own join code), placed so the clip starts 10 s before the moment."""
    from . import routes
    at = A.next_bar(posT + 0.6) if at is None else at
    lead = max(0.0, at - posT)
    keep = routes.PRE, routes.POST
    routes.PRE, routes.POST = PRE_S + lead, max(2.0, POST_S - lead)
    try:
        r = {"a": A.title, "t_out": float(at), "steps": [{"b": B.title, "t_in": float(t_in), "bars": None, "style": style}]}
        y, _ = routes.render_audio(by, r)
    finally:
        routes.PRE, routes.POST = keep
    return y, PRE_S + lead, r


BLEND_LONG = False   # 2026-12-07 user: transitions still clunky - test whether long blends are smoother


def _best_blend(by, A, posT, B, t_land, rng, rising=False, unlocked_ok=False):
    """2026-12-02 user: the moment sets only offered 1-2 bar crossfades. Choose the blend the way the game does
    (states._layered): the taste model's best of the hand recipes + generated ones, with the same grid/tempo
    checks. Returns (style, t_in, at, name) or None when the game would fall back to a plain join."""
    from . import ab, grid, routes
    from .feed import join_name
    from .states import StateDirector as SD
    long_ok = 32 * A._period() <= 16.0 and 32 * B._period() <= 16.0
    short = (rising and not BLEND_LONG) or not long_ok      # 2026-12-07: BLEND_LONG = 8-bar blends even when rising
    bars = SD.LAYER_BARS if short else 8
    names = [n for n, _ in SD.LAYERED]
    pool = [f"{n}{bars}" for n in names] + [ab._gen_sample(rng, True, 4 if short else (8 if BLEND_LONG or rng.random() < 0.8 else 4))
                                            for _ in range(12)]
    pool = list(dict.fromkeys(pool))
    drop = routes.lands_on_drop(B, t_land)
    at = A.next_bar(posT + 0.6)
    base = {"a": A.title, "t_out": float(at), "steps": [{"b": B.title, "t_in": float(t_land), "bars": None, "style": "xfade1"}]}
    cands = []
    for st in pool:
        routes.register_gen(st)
        cands.append(dict(base, steps=[dict(base["steps"][0], style=st)], _plan=routes.layer_plan(st, drop),
                          _pctx={"locked": 1.0, "bridge": 0.0, "glide": float(routes.STRETCH == "glide")}))
    sc = ab.taste_many(by, cands)
    for k in sorted(range(len(pool)), key=lambda j: -sc[j]) if sc else []:
        style = pool[k]
        t_in = routes.lead_start(B, t_land, style)
        if t_in is None or t_in < 0:
            continue
        blend = routes._bars_len(B, t_in, routes.LEAD_STYLES.get(style, SD.LAYER_BARS))
        if not (grid.ok(A, at, at + blend * 1.1) and grid.ok(B, t_in, t_land + 2.0) and routes.tempo_match(A, at + 1, B, t_in + 1)
                and grid.warp_positions(A, at, B, t_in, int(blend * routes.SR), routes.SR) is not None):
            continue                                  # too long for the steady stretch: try the next-best recipe
        return style, float(t_in), float(at), join_name(style)
    if not unlocked_ok:
        return None
    # no beat-locked blend fits (grid glitch / tempo drift): the game's free-running blend, as for its bridges
    pool = list(dict.fromkeys(ab._gen_sample(rng, False, bars) for _ in range(16)))
    cands = []
    for st in pool:
        routes.register_gen(st)
        cands.append(dict(base, steps=[dict(base["steps"][0], style=st)], _plan=routes.layer_plan(st, drop),
                          _pctx={"locked": 0.0, "bridge": 1.0, "glide": float(routes.STRETCH == "glide")}))
    sc = ab.taste_many(by, cands)
    for k in sorted(range(len(pool)), key=lambda j: -sc[j]) if sc else []:
        t_in = routes.lead_start(B, t_land, pool[k])
        if t_in is not None and t_in >= 0 and not (B is A and abs(t_in - at) < 4 * bars * B._period()):
            return pool[k], float(t_in), float(at), join_name(pool[k]) + ", not beat-locked"
    return None


def blend_spans(by, q):
    """2026-12-02: [start, end, name] of each option's blend inside its clip (None = no change), for the page."""
    out = []
    for k, clip in enumerate(q["clips"]):
        ch = (q.get("changes") or [None] * len(q["clips"]))[k]
        try:
            rec = json.load(open(os.path.join(REV, clip[:-4] + ".json"), encoding="utf-8"))["route"]
        except Exception:
            rec = {}
        kind, steps = rec.get("kind"), rec.get("steps") or []
        label = q["options"][k]["label"]
        span = None
        if kind == "rest" and ch is not None:
            span = [ch, ch + REST_OUT_S, "fade out"]
        elif kind == "fade_in":
            m = re.search(r"over (\d+(?:\.\d+)?) s", label)
            span = [PRE_S, PRE_S + (float(m.group(1)) if m else 3.0), "fade in"]
        elif steps and ch is not None:
            st = steps[-1]
            style, B = str(st.get("style")), by.get(st.get("b"))
            if style in ("punch", "cut") or kind == "hit_in":
                span = [ch, ch + 0.25, "punch"]
            elif B is not None:
                m = re.match(r"gen(\d+)_", style) or re.search(r"(\d+)d?$", style)
                bars = int(m.group(1)) if m else 1
                span = [ch, ch + bars * 4 * B._period(), f"{bars}-bar blend"]
        out.append(None if span is None else [round(float(span[0]), 2), round(float(span[1]), 2), span[2]])
    return out


def _options(kind, x, rows, i, plays, by):
    """2-4 responses: (label, audio at routes.SR, change time in the clip or None, route record)."""
    from . import routes
    from .states import StateDirector, role_of
    sr = routes.SR
    R = rows[i]
    A, posT = R["track"], R["pos"]
    y_all = routes._audio(A)
    keep = lambda: routes._take(y_all, posT - PRE_S, PRE_S + POST_S)
    out = []

    def add(label, y, ch, route):
        out.append((label, y, ch, route))

    quick_to = {}

    def director():                                     # what the director actually did within 4 s
        c = next((pl for pl in plays if R["t"] - 0.5 <= pl["t"] <= R["t"] + 4 and pl["a"] is A), None)
        if c is None:
            return None
        cue = c["cue"]
        q = cue.route or {}
        at = cue.at if cue.at is not None else posT + (cue.delay or 0)
        steps = q.get("steps")
        simplified = False
        if steps and q.get("layered"):                 # the real layered AI blend the mod played
            from . import routes
            from .feed import join_name
            st = steps[-1]
            T = by.get(st["b"])
            if T is None:
                return None
            routes.register_gen(st["style"])
            where = "same song" if T is A else T.title.split(" - ")[-1][:28]
            y, ch, r = _move(by, A, posT, T, st["t_in"], st["style"], at=max(at, posT + 0.05))
            return (f"What the mod does: {join_name(st['style'])}, {where} ({role_of(T.segment_at(st.get('land', st['t_in']) + 0.05))})", y, ch, r)
        if steps:
            st = steps[-1]
            style = st["style"] if len(steps) == 1 else "xfade2"
            T, t_in = by.get(st["b"]), st["t_in"]
        else:
            T, t_in = cue.track, cue.start
            style = {"punch": "punch", "blend": "xfade1", "plain": "xfade1", "seam": "xfade1"}.get(cue.style, "xfade1")
            if simplified:
                style = "xfade2"
        if T is None:
            return None
        where = "same song" if T is A else T.title.split(" - ")[-1][:28]
        how = "quick" if "quick" in str(q.get("by", "")) else "planned"
        if how == "quick":
            quick_to["move"] = (T, t_in)              # 2026-12-02: also offered as a long AI blend, to compare
        y, ch, r = _move(by, A, posT, T, t_in, style, at=max(at, posT + 0.05))
        return (f"What the mod does: {how} move, {where} ({role_of(T.segment_at(t_in + 0.05))}){' - blend simplified' if simplified else ''}", y, ch, r)

    import random as _rnd
    brng = _rnd.Random(int(R["t"] * 10))

    def same(roles, label, style="xfade1", strongest=False, punch=False):
        s = _seg_of_role(A, roles, posT, strongest=strongest)
        if s is None:
            return False
        t_in = StateDirector._land(A, s)
        at = A.beat_after(posT + 0.05) if punch else None
        if not punch:                                  # the game's own blend choice, not a fixed crossfade
            b = _best_blend(by, A, posT, A, t_in, brng, rising=kind in ("approach", "fight", "boss", "rest_end"))
            if b:
                style, t_in, at, name = b
                label = re.sub(r"\(\d-bar blend\)", f"({name})", label)
            else:
                label = re.sub(r"\(\d-bar blend\)", "(plain join: beat grid not steady for a layered blend)", label)
        y, ch, r = _move(by, A, posT, A, t_in, style, at=at)
        add(label, y, ch, r)
        return True

    def rest_out():
        y = keep().copy()
        at = A.next_bar(posT + 0.6) - (posT - PRE_S)
        tt = np.arange(len(y), dtype=np.float32) / sr
        env = np.clip(1 - (tt - at) / REST_OUT_S, 0, 1).astype(np.float32)
        add("Fade to silence (rest)", y * env[:, None], at, {"a": A.title, "t_out": posT, "steps": [], "kind": "rest"})

    def fight_song():
        pool = [t for t in by.values() if t is not A and _fight_ready(t)
                and abs(t.tempo - A.tempo) / max(1.0, A.tempo) < 0.08]
        pool = pool or [t for t in by.values() if t is not A and _fight_ready(t)]
        return brng.choice(pool) if pool else None

    def switch_song(why):                               # 2026-12-05: the option missing when the song can't fight
        T = fight_song()
        if T is None:
            return
        s3 = _seg_of_role(T, ("build",), 0.0) or _seg_of_role(T, ("skirmish", "horde", "peak"), 0.0, min_len=4.0)
        if s3 is None:
            return
        t_land = StateDirector._land(T, s3)
        b = _best_blend(by, A, posT, T, t_land, brng, rising=True, unlocked_ok=True)
        style, t_in, at, name = b if b else ("xfade2", t_land, None, "2-bar blend")
        y, ch, r = _move(by, A, posT, T, t_in, style, at=at)
        add(f"Switch to a fight-ready song's {role_of(s3)} ({name}): {T.title.split(' - ')[-1][:28]}", y, ch, r)

    if kind in ("lull", "rest_start"):
        d = director() if kind == "lull" else None
        if d:
            add(*d)
        long_done = False
        if "move" in quick_to:                         # user 2026-12-02: quick vs long, same move - let the ratings decide
            T, t_land = quick_to["move"]
            b = _best_blend(by, A, posT, T, t_land, brng, unlocked_ok=True)
            if b:
                style, t_in, at, name = b
                y, ch, r = _move(by, A, posT, T, t_in, style, at=at)
                add(f"Same move as the mod, as a long blend ({name})", y, ch, dict(r, kind="quick_as_long"))
                long_done = True
        add("Keep the song going", keep(), None, {"a": A.title, "t_out": posT, "steps": [], "kind": "keep"})
        if long_done:
            rest_out()
            same(("bridge",), "The song's own breakdown (1-bar blend)") or same(("explore",), "The song's calm part (1-bar blend)")
        else:
            same(("bridge",), "The song's own breakdown (1-bar blend)") or same(("explore",), "The song's calm part (1-bar blend)")
            rest_out()
        if kind == "rest_start" and len(out) < 4:
            same(("explore",), "The song's calm part (2-bar blend)", style="xfade2")
    elif kind == "rest_end":
        sil = np.zeros((int((PRE_S + POST_S) * sr), 2), np.float32)
        y = keep()
        fade = {"fight": 0.05, "objective": 2.0, "enemies": 3.0}.get(x.get("why"), 6.0)
        env = np.zeros(len(y), np.float32)
        n0, n1 = int(PRE_S * sr), int((PRE_S + fade) * sr)
        env[n0:n1] = np.linspace(0, 1, n1 - n0, dtype=np.float32)
        env[n1:] = 1
        d = director()
        if d and x.get("why") == "fight":
            lab, yd, ch, r = d
            e2 = np.zeros(len(yd), np.float32)
            e2[int(ch * sr):] = 1
            add("Back in with the fight's change (what the mod does)", yd * e2[:, None], ch, r)
        else:
            add(f"Fade back in over {fade:.0f} s (what the mod does)", y * env[:, None], PRE_S, {"a": A.title, "t_out": posT, "steps": [], "kind": "fade_in"})
        s = _seg_of_role(A, ("skirmish", "horde", "build") if x.get("why") in ("fight", "enemies") else ("explore", "build"), posT)
        if s is not None:
            t_in = StateDirector._land(A, s)
            yy = routes._take(y_all, t_in - PRE_S, PRE_S + POST_S)
            e3 = np.zeros(len(yy), np.float32)
            e3[int(PRE_S * sr):] = 1
            add(f"Hit straight in on its {role_of(s)} part", yy * e3[:, None], PRE_S, {"a": A.title, "t_out": posT, "steps": [{"b": A.title, "t_in": t_in, "style": "cut"}], "kind": "hit_in"})
        if x.get("why") in ("fight", "enemies") and not _fight_ready(A) or len(out) < 3:
            T = fight_song()
            if T is not None:
                s3 = _seg_of_role(T, ("build",), 0.0) or _seg_of_role(T, ("skirmish", "horde", "peak"), 0.0, min_len=4.0)
            if T is not None and s3 is not None:
                t3 = StateDirector._land(T, s3)
                yy = routes._take(routes._audio(T), t3 - PRE_S, PRE_S + POST_S)
                e3 = np.zeros(len(yy), np.float32)
                e3[int(PRE_S * sr):] = 1
                add(f"Back in on a different song's {role_of(s3)}: {T.title.split(' - ')[-1][:28]}", yy * e3[:, None], PRE_S,
                    {"a": A.title, "t_out": posT, "steps": [{"b": T.title, "t_in": t3, "style": "cut"}], "kind": "hit_in"})
        add("Stay silent", sil, None, {"a": A.title, "t_out": posT, "steps": [], "kind": "silent"})
    elif kind == "microlull":
        from . import routes as _r
        rh = _r._stem(A, "rhythm")
        back = float(x.get("back", 10.0))
        if rh is not None:
            y = keep()
            r_ = _r._take(rh, posT - PRE_S, PRE_S + POST_S)
            n = min(len(y), len(r_))
            tt = np.arange(n, dtype=np.float32) / sr
            t_in, t_out = PRE_S, PRE_S + max(2.0, back)
            g = np.ones(n, np.float32)
            g[(tt >= t_in)] = 1 - (1 - 0.15) * np.clip((tt[tt >= t_in] - t_in) / 0.5, 0, 1)
            m = tt >= t_out
            g[m] = 0.15 + 0.85 * np.clip((tt[m] - t_out) / 4.0, 0, 1)
            yy = y.copy()
            yy[:n] = r_[:n] + g[:, None] * (y[:n] - r_[:n])
            add(f"What the mod does now: drums + bass only, the rest back over 4 s as the wave returns ({back:.0f} s later)",
                yy, PRE_S, {"a": A.title, "t_out": posT, "steps": [], "kind": "microlull_strip", "follow": {"at": round(t_out, 2)}})
        add("Keep the song going", keep(), None, {"a": A.title, "t_out": posT, "steps": [], "kind": "keep"})
        same(("bridge",), "Into the song's breakdown (1-bar blend)") or same(("explore",), "Into the song's calm part (1-bar blend)")
    elif kind in ("swing", "window"):
        from . import routes as _r
        rh = _r._stem(A, "rhythm")
        if rh is not None:
            y = keep()
            r_ = _r._take(rh, posT - PRE_S, PRE_S + POST_S)
            n = min(len(y), len(r_))
            g, gs = _follow_gain(rows, i, n, sr)
            yy = y.copy()
            yy[:n] = r_[:n] + g[:, None] * (y[:n] - r_[:n])
            dips = [round(k * STEP, 2) for k in range(1, len(gs)) if gs[k] < 0.5 <= gs[k - 1]]
            duck, on = [], None                            # trainer lanes: where it's down to drums + bass
            for k in range(len(gs) + 1):
                d_ = k < len(gs) and gs[k] < 0.5
                if d_ and on is None:
                    on = k
                elif not d_ and on is not None:
                    duck.append({"name": "drums + bass only", "t0": round(on * STEP, 2), "t1": round(k * STEP, 2)}); on = None
            add("Stems follow the crowd (set 5A, all the time): drums + bass when you clear them, the rest back as they build",
                yy, None, {"a": A.title, "t_out": posT, "steps": [], "kind": "stems_follow", "marks": dips, "layers": duck})
            # 2026-12-06 user: the learned blending was "thrown out the window" in these sets (hand-rolled hard cuts,
            # rated clunky and late). Now: the song's parts change with the game's own learned blends, and the hits
            # land on top of that. (The hand-cut remix is kept out: MOMENT_CUTMIX=1 brings it back.)
            try:
                ln = _learned(by, A, posT, rows, i, sr, brng)
            except Exception as e:
                ln = None
                print("   learned blends skipped:", repr(e)[:200], flush=True)
            if ln:
                yl, lmarks, lspans, lroute, lnames = ln
                add(f"Learned blends follow the crowd: {len(lnames)} change{'s' if len(lnames) > 1 else ''} ({', '.join(dict.fromkeys(lnames))[:80]})",
                    yl, None, dict(lroute, kind="learned", marks=lmarks, layers=lspans))
                try:
                    lv = _live(A, posT, rows, i, sr, base=(yl.copy(), lmarks, list(lspans), len(lnames)))
                except Exception as e:
                    lv = None
                    print("   learned + hits skipped:", repr(e)[:160], flush=True)
                if lv:
                    yh, hmarks, hspans, nre = lv
                    kinds_ = sorted({sp.get("why", sp["name"]) for sp in hspans if sp.get("why")})
                    if nre > len(lnames):
                        add("Learned blends + instant hits" + (f" ({', '.join(kinds_[:4])})" if kinds_ else ""), yh, None,
                            dict(lroute, kind="learned_live", marks=hmarks, layers=hspans))
            # 2026-12-07 user: "we just need to get the transitions seamless" - same plan, long (8-bar) blends only
            global BLEND_LONG
            BLEND_LONG = True
            try:
                lg = _learned(by, A, posT, rows, i, sr, random.Random(brng.random()))
            except Exception as e:
                lg = None
                print("   long learned blends skipped:", repr(e)[:200], flush=True)
            finally:
                BLEND_LONG = False
            if lg and (not ln or lg[3] != ln[3]):
                yg, gmarks, gspans, groute, gnames = lg
                add(f"Learned blends, long (8 bars): {len(gnames)} change{'s' if len(gnames) > 1 else ''} ({', '.join(dict.fromkeys(gnames))[:80]})",
                    yg, None, dict(groute, kind="learned_long", marks=gmarks, layers=gspans))
            if os.environ.get("MOMENT_CUTMIX") or not ln:
                try:
                    cm = _cutmix(A, posT, rows, i, sr)
                except Exception as e:
                    cm = None
                    print("   cut remix skipped:", repr(e)[:160], flush=True)
                if cm:
                    yc, cmarks, cspans, ncut = cm
                    add(f"Live remix: cuts between the song's parts to match the crowd ({ncut} cuts, masked)", yc, None,
                        {"a": A.title, "t_out": posT, "steps": [], "kind": "cutmix", "marks": cmarks, "layers": cspans})
            try:
                rb = _remix(A, posT, rows, i, yy, gs, sr, bold=True)
            except Exception as e:
                rb = None
                print("   bold remix skipped:", repr(e)[:120], flush=True)
            if rb:
                yb, bmarks, bnames, bspans = rb
                add("Stems follow + remix (bold): " + ", ".join(dict.fromkeys(bnames)), yb, None,
                    {"a": A.title, "t_out": posT, "steps": [], "kind": "stems_remix_bold", "marks": bmarks, "layers": duck + bspans})
        dj = _dj_chain(by, A, posT, rows, i, brng) if kind == "swing" else None
        if dj:
            y, marks, names, dspans = dj
            add(f"DJ inside the song: {'; '.join(names)}", y, marks[0], {"a": A.title, "t_out": posT, "steps": [], "kind": "dj",
                                                                       "marks": marks, "layers": dspans})
        add("Keep the song going", keep(), None, {"a": A.title, "t_out": posT, "steps": [], "kind": "keep"})
    elif kind == "breakdown":
        d = director()
        if d:
            add(*d)
        add(f"Let the song's own breakdown play ({x.get('next_len', 0):.0f} s)", keep(), None,
            {"a": A.title, "t_out": posT, "steps": [], "kind": "keep"})
        others = [t for t in by.values() if t is not A and not getattr(t, "chill", False)
                  and abs(t.tempo - A.tempo) / max(1.0, A.tempo) < 0.08 and _seg_of_role(t, ("horde", "peak"), 0.0) is not None]
        if others:
            T = brng.choice(others)
            s2 = _seg_of_role(T, ("horde", "peak"), 0.0)
            t_in = StateDirector._land(T, s2)
            b = _best_blend(by, A, posT, T, t_in, brng, unlocked_ok=True)
            style, at, name = ("xfade2", None, "2-bar blend")
            if b:
                style, t_in, at, name = b
            y, ch, r = _move(by, A, posT, T, t_in, style, at=at)
            add(f"Another song's fight part ({name}): {T.title.split(' - ')[-1][:28]}", y, ch, r)
            # (punch variant dropped 2026-12-05: 'too intense / wrong moment' 2 of 2)
    elif kind == "approach":
        add("Keep the song going (only the level rises)", keep(), None, {"a": A.title, "t_out": posT, "steps": [], "kind": "keep"})
        same(("build",), "Into the song's build-up now (2-bar blend)", style="xfade2")
        same(("skirmish", "horde"), "Straight into a fight part (punch)", style="punch", punch=True)
        switch_song("approach")
    elif kind in ("fight", "boss", "objective"):
        d = director()
        if d:
            add(*d)
        add("Keep the song going", keep(), None, {"a": A.title, "t_out": posT, "steps": [], "kind": "keep"})
        if kind == "boss":
            same(("peak", "horde"), "Same song, its strongest part (punch)", style="punch", strongest=True, punch=True)
        else:
            same(("skirmish", "horde"), "Same song, a fight part (1-bar blend)")
            same(("skirmish", "horde", "peak"), "Same song, a fight part (punch on the beat)", style="punch", punch=True)
    out = [_follow(o, rows, i, A, posT, by) for o in out]
    # one of each label, at most 4
    seen, uniq = set(), []
    for o in out:                                   # same label or the same actual move (e.g. the mod's choice IS the breakdown)
        st_ = o[3].get("steps") or []
        sig = (o[3].get("kind"), round(o[2] or -1, 1), tuple((x.get("b"), round(float(x.get("t_in", 0)), 1), x.get("style")) for x in st_))
        if o[0] not in seen and sig not in seen:
            seen.add(o[0]); seen.add(sig); uniq.append(o)
    return uniq[:5]                                 # (5: swing sets compare subtle vs bold remix, 2026-12-05)


CALM_ROLES = ("explore", "bridge", "build")
FOLLOW_DUCK, FOLLOW_DOWN, FOLLOW_UP = 0.15, 1.7, 0.25   # melody floor; fall per s (~0.5 s); rise per s (~4 s) - as set 5A


def _crowd_curve(rows, i):
    """foe_20 over the clip (clip time 0 = PRE_S before the moment), with its rolling 15 s peak, at STEP."""
    a = i - int(PRE_S / STEP)
    seg = rows[max(0, a):i + int(POST_S / STEP)]
    c = np.array([r["foe20"] for r in seg], float)
    pk = np.array([max([r["foe20"] for r in rows[max(0, a + k - 75):a + k + 1]] + [8.0]) for k in range(len(seg))])
    return c, pk


def _follow_gain(rows, i, n, sr):
    """Set 5A, all the time: melody down fast when the crowd is cleared, back over ~4 s as it builds."""
    c, pk = _crowd_curve(rows, i)
    tgt = np.clip((c / pk - 0.3) / 0.2, 0, 1)            # <=30 % of the peak: drums + bass; >=50 %: everything
    # 2026-12-06 user (set 1A): it stripped back with 31 enemies still on you (31 of a 72 peak = "cleared").
    # A crowd that's still big is never a clear-out: 12+ within 20 m keeps everything, whatever the peak was.
    tgt = np.maximum(tgt, np.clip((c - 6) / 6, 0, 1))
    tgt = FOLLOW_DUCK + (1 - FOLLOW_DUCK) * tgt
    g = np.empty(len(tgt)); v = 1.0
    k0 = int(PRE_S / STEP)          # 2026-12-05 user: every option is the same song up to the moment, then reacts
    for k, t in enumerate(tgt):
        if k >= k0:
            v = max(t, v - FOLLOW_DOWN * STEP) if t < v else min(t, v + FOLLOW_UP * STEP)
        g[k] = v
    tt = np.arange(n) / sr
    return np.interp(tt, np.arange(len(g)) * STEP, g).astype(np.float32), g


REMIX_HOOK, REMIX_FILL, REMIX_IMPACT, REMIX_RISER = 0.7, 0.8, 0.85, 0.75


def _cutmix(A, posT, rows, i, sr):
    """2026-12-05 user: "cut between different parts of the song ... parts with the same sort of intensity to line up with
    what's happening on screen, masking the transitions". From the moment on, one beat before every bar line (causal: the
    crowd up to then), if the playing bar's intensity is far from the crowd's, jump to a phrase start (4-bar boundary) of
    the song whose intensity matches; at least 2 bars between cuts. Masks: going up - the last beat stutters (16ths) and
    the song's impact lands on the cut; going down - the old part's last beat echoes out under the new one.
    Returns (audio, [cut times], lanes, n cuts) or None."""
    from . import routes
    y_all = routes._audio(A)
    n = int((PRE_S + POST_S) * sr)
    t0 = posT - PRE_S
    out = routes._take(y_all, t0, PRE_S + POST_S).copy()[:n]
    db = np.asarray(A.downbeats or [], float)
    if len(db) < 16:
        return None
    bl = np.diff(db)
    med = float(np.median(bl))
    e = np.asarray(A.energy, float)
    if not len(e):
        return None
    bar_e = np.array([e[int(db[j]):max(int(db[j]) + 1, int(db[j + 1]))].mean() for j in range(len(db) - 1)])
    q = np.argsort(np.argsort(bar_e)) / max(1, len(bar_e) - 1)          # each bar's intensity rank in the song, 0..1
    ok_bar = np.abs(bl - med) < 0.1 * med                                 # bars on a steady grid
    secs = sorted({s.start for s in A.segments})
    phrase = np.zeros(len(bar_e), bool)
    for j in range(len(bar_e)):
        s0 = max([x for x in secs if x <= db[j] + 0.05] or [0.0])
        k0 = int(np.searchsorted(db, s0 - 0.05))
        phrase[j] = (j - k0) % 4 == 0
    c, pk = _crowd_curve(rows, i)
    beat = med / 4
    imp = routes._callout(A, "impact", 1.5)
    # output bar lines follow whatever part is playing: after a cut, the new part's own bar lengths
    jb = int(np.searchsorted(db, t0 + PRE_S))
    if jb + 2 >= len(db):
        return None
    src, t_line = jb, float(db[jb] - t0)     # song bar `src` starts at clip time t_line
    last_cut, marks, lanes, ncut, k = -99, [], [], 0, 0

    def name_of(qv):
        return "big part" if qv >= 0.66 else "mid part" if qv >= 0.33 else "sparse part"

    part_t0, part_name = t_line, name_of(q[min(src, len(q) - 1)])
    while True:
        k += 1
        if src + 1 >= len(db):
            break
        t_line = t_line + float(db[src + 1] - db[src])      # the next bar line, as it will be heard
        if t_line >= PRE_S + POST_S - 0.5:
            break
        t_dec = t_line - beat                               # decide one beat before the bar line
        kk = min(len(c) - 1, max(0, int(t_dec / STEP)))
        tq = float(np.clip((c[kk] / max(pk[kk], 8.0) - 0.15) / 0.75, 0, 1))
        tq = max(tq, float(np.clip((c[kk] - 5) / 25, 0, 1)))   # 2026-12-06: 30 still near is a big part, whatever the peak
        nxt = src + 1                                        # where the song would go anyway
        if nxt >= len(q):
            break
        cut_to = None
        # 2026-12-06 user: "music randomly goes calm ... but you're still balls deep in the horde" - with 15+ near, a
        # quiet next bar is always cut away from (no 2-bar wait); otherwise the usual rule
        horde_calm = c[kk] >= 15 and q[nxt] < 0.4
        # 2026-12-06 ratings: "clunky transition" on 15 of 21 cut/live options. Cuts now wait >= 4 bars and land on the
        # playing part's own phrase line (every 4 bars), unless the mismatch is big (>0.5) or it's going calm mid-horde.
        gap = abs(q[nxt] - tq)
        urgent = horde_calm or gap > 0.5
        if (k - last_cut >= 4 or horde_calm) and (gap > 0.35 or horde_calm) and (urgent or phrase[nxt]):
            cand = [j for j in range(len(q) - 4) if phrase[j] and ok_bar[j] and abs(j - nxt) > 2]
            if cand:
                cut_to = min(cand, key=lambda j: (abs(q[j] - tq), abs(j - nxt)))
                if abs(q[cut_to] - tq) >= abs(q[nxt] - tq) - 0.1:
                    cut_to = None
        if cut_to is None:
            src = nxt
            continue
        # render: from this output bar line, play the song from bar cut_to
        a0 = int(t_line * sr)
        tail = routes._take(y_all, db[cut_to], (n - a0) / sr + 0.1)[:n - a0]
        if len(tail) < n - a0:
            break
        up = q[cut_to] > q[nxt]
        xf = int(0.012 * sr)
        old = out[a0:a0 + xf].copy()
        out[a0:] = tail
        out[a0:a0 + xf] = old * np.linspace(1, 0, xf)[:, None] + tail[:xf] * np.linspace(0, 1, xf)[:, None]
        bq = int(beat * sr)
        if up and a0 - bq > 0:                                # impact on the cut (2026-12-06 user: no stutter)
            if imp is not None and a0 + len(imp) <= n:
                out[a0:a0 + len(imp)] += 1.1 * imp
            lanes.append({"name": "impact", "t0": round(a0 / sr, 2), "t1": round(t_line + 0.4, 2)})
        elif not up:                                          # echo the old part's last beat out under the new one
            cell = routes._take(y_all, db[nxt] - beat, beat)
            for r, g in enumerate((0.5, 0.3, 0.18, 0.1)):
                p0 = a0 + r * (bq // 2)
                m = min(len(cell), n - p0)
                if m > 0:
                    out[p0:p0 + m] += g * cell[:m]
            lanes.append({"name": "echo out", "t0": round(t_line, 2), "t1": round(t_line + 2 * beat, 2)})
        lanes.append({"name": part_name, "t0": round(part_t0, 2), "t1": round(t_line, 2)})
        part_t0, part_name = t_line, name_of(q[cut_to])
        marks.append(round(t_line, 2))
        src, last_cut, ncut = cut_to, k, ncut + 1
    if not ncut:
        return None
    lanes.append({"name": part_name, "t0": round(part_t0, 2), "t1": round(PRE_S + POST_S, 2)})
    a_ = np.abs(out)
    over = a_ > 0.9
    if over.any():
        out[over] = np.sign(out[over]) * (0.9 + 0.1 * np.tanh((a_[over] - 0.9) / 0.1))
    return out.astype(np.float32), marks, lanes, ncut


def _build(out, a0, l0, period, sr):
    """Bold remix build (in place): over [a0, l0) the song's low end is swept out (high-pass rising 30 Hz -> 700 Hz in
    16 steps), and its last beat before the landing stutters as a 16th-note roll."""
    from scipy.signal import butter, sosfilt
    n = l0 - a0
    if n <= int(0.5 * sr):
        return
    steps = 16
    for j in range(steps):
        b0, b1 = a0 + j * n // steps, a0 + (j + 1) * n // steps
        fc = 30 * (700 / 30) ** ((j + 1) / steps)
        sos = butter(2, fc, "highpass", fs=sr, output="sos")
        pad = min(b0, int(0.05 * sr))                      # a little run-in so each block's filter has settled
        seg = sosfilt(sos, out[b0 - pad:b1], axis=0)[pad:]
        out[b0:b1] = seg.astype(out.dtype)
    # (the 16th-note roll before the landing was removed 2026-12-06 - user: "I don't like the stutter")


def _remix(A, posT, rows, i, y, gs, sr, bold=False):
    """2026-12-05 user: stems-follow (5A) is half of it; the other half is remixing the song on the fly with its own
    elements to emphasise the moment. On top of the stems-follow mix (y), all from the playing song and beat-locked:
      - its strongest section's drums layered in while the crowd is near its peak,
      - its hook (melody only, no vocals) once on the bar after the crowd tops out,
      - its drum fill ending on the bar where the stems come back after a clear-out.
    Returns (audio, [clip times], [names]) or None when the song can't be locked (unsteady grid)."""
    from . import grid, hooks, routes, vocals
    from .song_roles import role_of
    n = len(y)
    t0 = posT - PRE_S
    db = np.asarray(A.downbeats or [], float)
    if len(db) < 8 or not grid.ok(A, t0, t0 + n / sr):
        return None
    c, pk = _crowd_curve(rows, i)
    out, marks, names, spans = y.copy(), [], [], []
    tt = np.arange(n) / sr

    def audible(el, a0, g=1.0):
        """2026-12-05 user: don't credit sounds that make no difference - skip an element buried > 12 dB under the song."""
        seg = out[a0:a0 + len(el)]
        return len(seg) == len(el) and g * np.sqrt((el ** 2).mean()) >= np.sqrt((seg ** 2).mean() + 1e-12) * 10 ** (-12 / 20)

    def bar_after(t_clip):
        k = np.searchsorted(db, t0 + t_clip)
        return None if k >= len(db) else float(db[k] - t0)

    def lay(src, src_t, at_clip, m, loop=None):
        """m samples of src (a stem array) from song time src_t, beat-locked onto the clip from at_clip."""
        pos = grid.warp_positions(A, src_t, A, t0 + at_clip, m, sr)
        if pos is None:
            return None
        if loop:
            pos = src_t + np.mod(pos - src_t, loop)
        idx = np.clip((pos * sr).astype(np.int64), 0, len(src) - 1)
        return src[idx]

    # 1. (2026-12-05 round 2: doubling the peak section's drums sounded busier, not bigger - 1 bad, 2 close.)
    #    The song's own impacts and risers instead, all causal:
    #    - impact on the next beat when the crowd jumps (+5 within 1 s), at most every 6 s
    #    - riser from the next bar once the crowd has been climbing for 2 s, landing on a bar line
    beats = np.asarray(A.beats or [], float)
    last_imp = -1e9
    imp = routes._callout(A, "impact", 1.5)
    k1 = int(PRE_S / STEP)                       # nothing before the moment
    for k in range(max(5, k1), len(c)):
        tk = k * STEP
        if imp is not None and c[k] - c[k - 5] >= 5 and tk - last_imp >= 6.0:
            kb = np.searchsorted(beats, t0 + tk)
            if kb < len(beats):
                at = float(beats[kb] - t0)
                a0 = int(at * sr)
                if a0 + len(imp) <= n and audible(imp, a0, 1.25 if bold else REMIX_IMPACT):
                    if bold:                            # make room: the song dips for one beat under the hit
                        bl = min(len(imp), int(A._period() * sr))
                        out[a0:a0 + bl] *= np.linspace(0.45, 1.0, bl, dtype=out.dtype)[:, None]
                    out[a0:a0 + len(imp)] += ((1.25 if bold else REMIX_IMPACT) * imp).astype(out.dtype)
                    marks.append(round(at, 2)); names.append("impact on the surge")
                    spans.append({"name": "impact", "t0": round(at, 2), "t1": round(at + len(imp) / sr, 2)})
                    last_imp = tk
    climb = [k for k in range(10, len(c)) if c[k] - c[k - 10] >= 4 and c[k] >= 6 and k * STEP >= PRE_S]
    if climb:
        at = bar_after(climb[0] * STEP)
        rs = routes._callout(A, "riser", 2 * 4 * A._period())
        if at is not None and rs is not None:
            land = bar_after(at + len(rs) / sr - 0.05)          # play it so it ends on a bar line
            if land is not None:
                a0 = int(land * sr) - len(rs)
                if a0 >= int(at * sr) - 1 and a0 + len(rs) <= n and audible(rs, a0, 1.1 if bold else REMIX_RISER):
                    if bold:
                        _build(out, a0, int(land * sr), A._period(), sr)
                        spans.append({"name": "build (bass cut)", "t0": round(a0 / sr, 2), "t1": round(land, 2)})
                        if imp is not None and int(land * sr) + len(imp) <= n:
                            l0 = int(land * sr)
                            out[l0:l0 + len(imp)] += (1.1 * imp).astype(out.dtype)
                            spans.append({"name": "impact", "t0": round(land, 2), "t1": round(land + len(imp) / sr, 2)})
                    out[a0:a0 + len(rs)] += ((1.1 if bold else REMIX_RISER) * rs).astype(out.dtype)
                    marks.append(round(a0 / sr, 2)); names.append("riser into the push")
                    spans.append({"name": "riser", "t0": round(a0 / sr, 2), "t1": round(land, 2)})
    # 2. the hook once, on the bar after the crowd first reaches ~its peak (causal: only what has happened so far -
    #    2026-12-05 user: the sets must not know the future, the game can't)
    h = hooks.near(A, posT)
    js = [k for k in range(int(PRE_S / STEP), len(c)) if c[k] >= 8 and c[k] >= 0.75 * pk[k]]   # (was 12 / 0.9: never fired)
    j = js[0] if js else None
    if h and j is not None:
        at = bar_after(j * STEP)
        m = int(h["len"] * sr)
        if at is not None and at * sr + m <= n and not vocals.sung(A, h["t"], h["len"])                 and not vocals.sung(A, t0 + at, h["len"]):
            mel = hooks.melodic(A, 0.0, n=len(routes._audio(A)))      # whole-song melodic part (mix minus drums+bass)
            hk = lay(mel, h["t"], at, m)
            if hk is not None and audible(hk, int(at * sr), 1.0 if bold else REMIX_HOOK):
                f = np.minimum(1, np.minimum(np.arange(m), m - np.arange(m)) / (0.05 * sr))[:, None]
                a0 = int(at * sr)
                out[a0:a0 + m] += ((1.0 if bold else REMIX_HOOK) * f * hk).astype(out.dtype)
                marks.append(round(at, 2)); names.append("its hook on top")
                spans.append({"name": "hook", "t0": round(at, 2), "t1": round(at + m / sr, 2)})
    # 3. a fill as the stems start coming back (causal: starts on the first bar after the return begins, never before)
    rises = [k * STEP for k in range(1, len(gs)) if gs[k] > gs[k - 1] + 1e-4 and not gs[k - 1] > (gs[k - 2] if k > 1 else 1) + 1e-4
             and gs[k - 1] < 0.5]
    for r in rises[:2]:
        at = bar_after(r)
        fl = routes._callout(A, "fill", 2 * 4 * A._period()) if at is not None else None
        if fl is not None and at * sr + len(fl) <= n and audible(fl, int(at * sr), REMIX_FILL):
            a0 = int(at * sr)
            out[a0:a0 + len(fl)] += (REMIX_FILL * fl).astype(out.dtype)
            marks.append(round(a0 / sr, 2)); names.append("fill as the stems return")
            spans.append({"name": "fill", "t0": round(a0 / sr, 2), "t1": round((a0 + len(fl)) / sr, 2)})
    if not marks:
        return None
    for sp in spans:
        if sp["t1"] is None:
            sp["t1"] = round(PRE_S + POST_S, 2)
    # soft-limit only the peaks (turning the whole clip down made every window "differ" - Main Theme 100 %, 2026-12-05)
    a_ = np.abs(out)
    over = a_ > 0.9
    if over.any():
        out[over] = (np.sign(out[over]) * (0.9 + 0.1 * np.tanh((a_[over] - 0.9) / 0.1))).astype(out.dtype)
    return out, sorted(marks), names, spans


BIG_BREEDS = ("berzerker", "crusher", "mauler", "ogryn", "bulwark", "rager", "executor", "gunner", "shotgunner")


def _hits(rows, i):
    """Instant events over the clip: (clip time, kind, strength, label), causal, at STEP.
    2026-12-06 user (set 1): don't react to the horde itself - "you're just in the horde, it doesn't need to react";
    react when something CHANGES: you break away from the crowd for a second (then hit again when you go back in),
    a pack of big enemies turns up, a huge multi-kill, the crowd wiped, a big hit, a teammate down.
      away / back  enemies within 10 m fall to under a third (or the nearest is 6 m+ after being on you), crowd still
                   around; back = they're on you again
      elites       2+ elites/specials (or 1 big one: berzerker, crusher, ogryn...) arrive within 25 m inside 2 s
      kills        8+ kills inside 0.6 s (a burster, a big cleave) - ordinary horde killing doesn't count
      surge        the crowd jumps +6 from quiet (under 12 near) - not the horde's own churn
      clear        the crowd wiped (from 10+ to a third)        hurt / downed as before"""
    a = i - int(PRE_S / STEP)
    seg = rows[max(0, a):i + int(POST_S / STEP)]
    out, last = [], {}
    away_since = None

    def fire(k, kind, strength, label, cool):
        tk = k * STEP
        if tk - last.get(kind, -1e9) >= cool:
            last[kind] = tk
            out.append((round(tk, 2), kind, float(strength), label))
            return True
        return False
    for k in range(10, len(seg)):
        r, p3, p5 = seg[k], seg[k - 3], seg[k - 5]
        f10 = r.get("foe10", 0)
        f10_was = max(x.get("foe10", 0) for x in seg[k - 10:k - 2])
        on_you = min(x.get("near", 999) for x in seg[k - 10:k - 2]) <= 3.5
        # break away / back in
        if away_since is None:
            if r["foe20"] >= 6 and ((f10_was >= 8 and f10 <= f10_was / 3) or (on_you and r.get("near", 999) >= 6)):
                if fire(k, "away", f10_was - f10, f10 > 0 and f"stepped away ({f10_was:.0f} -> {f10:.0f} close)" or "stepped away", 4.0):
                    away_since = (k, f10_was)
        else:
            k0, was = away_since
            if (f10 >= max(4, was / 2) or r.get("near", 999) <= 2.5) and k - k0 >= 2:
                fire(k, "back", 1, "back in", 0.0)
                away_since = None
            elif k - k0 >= 40:                          # 8 s out: that's not a breather any more
                away_since = None
        # a pack of big enemies arrives
        new_el = r.get("elite", 0) - seg[k - 10].get("elite", 0)
        big = any(b in (r.get("elite_breed") or "") for b in BIG_BREEDS)
        if new_el >= 2 or (new_el >= 1 and big and r.get("elite", 0) > seg[k - 1].get("elite", 0)):
            nm = (r.get("elite_breed") or "elite").replace("_", " ").replace("cultist ", "").replace("renegade ", "").replace("chaos ", "")
            fire(k, "elites", new_el, f"{new_el:.0f} {nm}{'s' if new_el > 1 else ''} arrive" if new_el > 1 else f"{nm} arrives", 8.0)
        dk = r.get("kills", 0) - p3.get("kills", 0)
        if dk >= 8:
            fire(k, "kills", dk, f"{dk:.0f} kills at once", 3.0)
        if p5["foe20"] < 12 and r["foe20"] - p5["foe20"] >= 6:
            fire(k, "surge", r["foe20"] - p5["foe20"], f"crowd arrives (+{r['foe20'] - p5['foe20']:.0f})", 6.0)
        pk = max(x["foe20"] for x in seg[max(0, k - 50):k + 1])
        if pk >= 10 and r["foe20"] <= max(3.0, pk / 3) and p5["foe20"] > max(3.0, pk / 3):
            fire(k, "clear", pk - r["foe20"], f"crowd wiped ({pk:.0f} -> {r['foe20']:.0f})", 8.0)
        if p5.get("tough", 100) - r.get("tough", 100) >= 40 or p5.get("hp", 100) - r.get("hp", 100) >= 15:
            fire(k, "hurt", 1, "big hit taken", 5.0)
        if r.get("down", 0) > seg[k - 1].get("down", 0):
            fire(k, "downed", 1, "teammate down", 6.0)
    return out


def _bar_rank(A):
    """Each bar's intensity rank in the song (0..1), which bars start a 4-bar phrase, and which sit on a steady grid."""
    db = np.asarray(A.downbeats or [], float)
    e = np.asarray(A.energy, float)
    if len(db) < 16 or not len(e):
        return None
    bl = np.diff(db)
    med = float(np.median(bl))
    bar_e = np.array([e[int(db[j]):max(int(db[j]) + 1, int(db[j + 1]))].mean() for j in range(len(db) - 1)])
    q = np.argsort(np.argsort(bar_e)) / max(1, len(bar_e) - 1)
    ok_bar = np.abs(bl - med) < 0.1 * med
    secs = sorted({s.start for s in A.segments})
    phrase = np.zeros(len(bar_e), bool)
    for j in range(len(bar_e)):
        s0 = max([x for x in secs if x <= db[j] + 0.05] or [0.0])
        phrase[j] = (j - int(np.searchsorted(db, s0 - 0.05))) % 4 == 0
    return db, q, phrase, ok_bar


# 2026-12-06: the learned-blend reaction's settings, tuned offline by conductor.tune (self-scoring search)
LEARN = {"thresh": 0.3, "gap_bars": 2, "far_bars": 8, "ahead_s": 6.0, "trend_cap": 15.0, "arr_p": 0.8, "arr_q": 0.7,
         "margin": 0.1, "floor_lo": 5.0, "floor_span": 25.0, "horde_n": 15.0}
_tuned = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "learn_tuned.json")
if os.path.exists(_tuned) and not os.environ.get("LEARN_DEFAULTS"):
    try:
        LEARN.update({k: v for k, v in json.load(open(_tuned, encoding="utf-8")).get("params", {}).items() if k in LEARN})
    except Exception:
        pass


def _learned(by, A, posT, rows, i, sr, rng, P=None):
    """2026-12-06 user: "all the blending stuff that we learned seems to be just thrown out the window" - the window
    sets hand-rolled hard cuts. Here every change of part is a REAL learned transition: the blend the game itself
    would pick (_best_blend: the taste model's best of the layered recipes + generated ones, with the grid/tempo
    checks) rendered by routes (the game's own join code), chained as one route through the 30 s. The crowd only
    decides WHEN (causal, decided a beat before the bar line) and TO WHAT energy (the song's part that matches).
    Returns (audio, marks, lanes, route, names) or None."""
    from . import routes
    P = dict(LEARN, **(P or {}))
    br = _bar_rank(A)
    if br is None:
        return None
    db, q, phrase, ok_bar = br
    total = PRE_S + POST_S
    n = int(total * sr)
    c, pk = _crowd_curve(rows, i)
    beat = float(np.median(np.diff(db))) / 4

    def bar_of(t):
        return int(np.clip(np.searchsorted(db, t + 0.05) - 1, 0, len(q) - 1))

    jb = int(np.searchsorted(db, posT + 0.05))           # first bar line after the moment
    if jb + 2 >= len(db):
        return None
    t, o = float(db[jb]), PRE_S + float(db[jb] - posT)  # song time t is heard at clip time o
    changes, steps, last_land = [], [], -99.0
    while o < total - 3.0:
        kk = min(len(c) - 1, max(0, int((o - beat) / STEP)))   # decide a beat before the bar line
        # a blend takes ~4 bars to land, so it aims at where the crowd is GOING (rated "late" 2026-12-06): the last
        # 2 s trend carried ~6 s ahead (rises only, capped at +15), and the arrival model's "they're coming" call
        k2 = max(0, kk - int(2.0 / STEP))
        ahead = c[kk] + float(np.clip((c[kk] - c[k2]) / 2.0 * P["ahead_s"], 0, P["trend_cap"]))
        tq = float(np.clip((ahead / max(pk[kk], 8.0) - 0.15) / 0.75, 0, 1))
        tq = max(tq, float(np.clip((ahead - P["floor_lo"]) / P["floor_span"], 0, 1)))  # 30 near is a big part, whatever the peak
        ri = i - int(PRE_S / STEP) + kk
        if 0 <= ri < len(rows) and (rows[ri].get("arr") or 0) >= P["arr_p"] and c[kk] < 8:
            tq = max(tq, P["arr_q"])                           # calm now, but the model says a wave is about to hit
        jc = bar_of(t)
        qc = float(q[jc])
        horde_calm = c[kk] >= P["horde_n"] and qc < 0.4
        if o - last_land >= P["gap_bars"] * 4 * beat and (abs(qc - tq) > P["thresh"] or horde_calm):
            far = int(P["far_bars"])
            cand = [j for j in range(len(q) - 8) if phrase[j] and ok_bar[j] and abs(j - jc) > far]
            if cand:
                j = min(cand, key=lambda j: (abs(q[j] - tq), abs(j - jc)))
                if abs(q[j] - tq) < abs(qc - tq) - P["margin"]:
                    b = _best_blend(by, A, t - 0.6 - 1e-3, A, float(db[j]), rng, rising=q[j] > qc, unlocked_ok=True)
                    if b is not None:
                        style, t_in, at, name = b
                        lead_ = routes._bars_len(A, t_in, routes.LEAD_STYLES[style]) if style in routes.LEAD_STYLES else 0.0
                        if abs(at - t) < 0.05 and o + lead_ <= total - 1.5:     # must land inside the clip
                            lead = routes._bars_len(A, t_in, routes.LEAD_STYLES[style]) if style in routes.LEAD_STYLES else 0.0
                            changes.append({"o": o, "t_in": t_in, "lead": lead, "style": style, "name": name,
                                            "up": bool(q[j] > qc), "at": t})
                            steps.append({"b": A.title, "t_in": float(t_in), "bars": None, "style": style})
                            last_land = o + lead
                            t = float(t_in)                     # from here the song plays from t_in (its lead first)
        nb = A.next_bar(t + 0.05)
        if nb is None or nb <= t:
            break
        o += nb - t
        t = nb
    if not changes:
        return None
    for k in range(len(changes) - 1):                    # each step plays until the next change starts
        ch, nx = changes[k], changes[k + 1]
        steps[k]["until"] = float(ch["t_in"] + (nx["o"] - ch["o"]) - ch["lead"])
    route = {"a": A.title, "t_out": float(changes[0]["at"]), "steps": steps}
    keep = routes.PRE, routes.POST
    routes.PRE, routes.POST = changes[0]["o"], max(2.0, total - changes[-1]["o"])
    try:
        y, seams = routes.render_audio(by, route)
    finally:
        routes.PRE, routes.POST = keep
    y = y[:n]
    if len(y) < n:
        y = np.vstack([y, np.zeros((n - len(y), 2), np.float32)])
    lanes = [{"name": ("blend up: " if ch["up"] else "blend down: ") + ch["name"], "t0": round(ch["o"], 2),
              "t1": round(ch["o"] + max(ch["lead"], 2 * 4 * beat), 2)} for ch in changes]
    marks = [round(ch["o"] + ch["lead"], 2) for ch in changes]
    return y.astype(np.float32), marks, lanes, route, [ch["name"] for ch in changes]


def _live(A, posT, rows, i, sr, base=None):
    """2026-12-05 "React live": the song's own parts cut to match the crowd (_cutmix), and every instant event (_hits)
    answered on the very next half-beat - not seconds later:
      kills (4+)  the song's impact; 8+ at once (a burster): the music stops dead for half a beat and slams back
      surge       impact            clear     low-pass dip for a bar, opening back up
      ability     a quick high-pass rise into an impact      hurt      muffled for a beat, recovering over a bar
      threat      the song's riser, landing on the next bar   downed    deep muffle, opening back up over 2 bars
    Returns (audio, marks, lanes, n reactions) or None."""
    from scipy.signal import butter, sosfilt
    from . import routes
    n = int((PRE_S + POST_S) * sr)
    cm = base if base is not None else _cutmix(A, posT, rows, i, sr)   # base: (audio, marks, lanes, n) to react on top of
    if cm:
        out, cut_marks, lanes, _nc = cm
        out = out.copy()
    else:
        out = routes._take(routes._audio(A), posT - PRE_S, PRE_S + POST_S).copy()[:n]
        cut_marks, lanes = [], []
    if len(out) < n:
        return None
    period = A._period()
    half = period / 2
    t0 = posT - PRE_S
    db = np.asarray(A.downbeats or [], float)
    k0 = int(np.searchsorted(db, t0 + PRE_S))
    if k0 >= len(db):
        return None
    anchors = sorted([float(db[k0] - t0)] + list(cut_marks))   # bar lines as heard (cuts land on bar lines)

    def grid_after(t, step):
        a = max([x for x in anchors if x <= t] or [anchors[0]])
        m = np.ceil((t - a) / step - 1e-6) if t > a else 0
        return a + m * step

    imp = routes._callout(A, "impact", 1.5)
    marks, nre, busy = list(cut_marks), 0, -1e9

    def lowpass(a0, a1, f0, f1, steps=12):
        L = a1 - a0
        for j in range(steps):
            b0, b1 = a0 + j * L // steps, a0 + (j + 1) * L // steps
            fc = f0 * (f1 / f0) ** ((j + 0.5) / steps)
            sos = butter(2, min(fc, 0.45 * sr), "lowpass", fs=sr, output="sos")
            pad = min(b0, int(0.05 * sr))
            out[b0:b1] = sosfilt(sos, out[b0 - pad:b1], axis=0)[pad:].astype(out.dtype)

    def hit(at, g=1.2):
        a0 = int(at * sr)
        if imp is not None and a0 + len(imp) <= n:
            out[a0:a0 + len(imp)] += (g * imp).astype(out.dtype)
            return True
        return False

    for tk, kind, strength, label in _hits(rows, i):
        if tk < PRE_S:
            continue                                     # identical lead-in for every option
        at = grid_after(tk + 0.03, half)
        a0 = int(at * sr)
        if at < busy or a0 + int(2 * period * sr) >= n:
            continue
        if kind in ("surge", "clear") and any(abs(at - c_) < 4 * period for c_ in cut_marks):
            continue                                     # 2026-12-06: the part cut already answers the crowd change
        done = None
        if kind == "kills":
            if strength >= 8:                            # stop dead for half a beat, slam back with the impact
                s1 = a0 + int(half * sr)
                f = int(0.008 * sr)
                out[a0:a0 + f] *= np.linspace(1, 0, f, dtype=out.dtype)[:, None]
                out[a0 + f:s1] = 0
                hit(s1 / sr, 1.4)
                done = ("stop + slam", at, s1 / sr + 0.5)
            elif hit(at):
                done = ("impact", at, at + 0.6)
        elif kind == "surge":                            # impact now, then the beat after it rolls as 16ths
            bq = int(period * sr) // 4
            hit(at)                                         # (no stutter after it - user 2026-12-06)
            done = ("impact", at, at + period)
        elif kind == "clear":
            bar = int(4 * period * sr)
            lowpass(a0, a0 + bar // 2, 4000, 350)
            lowpass(a0 + bar // 2, a0 + bar, 350, 12000)
            done = ("filter dip", at, at + 4 * period)
        elif kind == "ability":                          # impact now, the song swept open from thin over a beat
            from scipy.signal import butter as _b
            L = int(period * sr)
            hit(at, 1.3)
            for j in range(8):
                b0, b1 = a0 + j * L // 8, a0 + (j + 1) * L // 8
                sos = _b(2, 1500 * (40 / 1500) ** ((j + 1) / 8), "highpass", fs=sr, output="sos")
                pad = min(b0, int(0.05 * sr))
                out[b0:b1] = sosfilt(sos, out[b0 - pad:b1], axis=0)[pad:].astype(out.dtype)
            done = ("impact + sweep", at, at + period)
        elif kind == "hurt":
            lowpass(a0, a0 + int(period * sr), 500, 500, steps=2)
            lowpass(a0 + int(period * sr), a0 + int(4 * period * sr), 500, 14000)
            done = ("muffled", at, at + 4 * period)
        elif kind == "away":                             # breathe: the song pulls back while you're out of it
            nxt_back = next((t_ for t_, k_, _s, _l in _hits(rows, i) if k_ == "back" and t_ > tk), None)
            end = min(nxt_back if nxt_back is not None else tk + 6.0, tk + 6.0, (n / sr) - 0.1)
            b1 = int(grid_after(end + 0.03, half) * sr)
            if b1 - a0 > int(0.4 * sr):
                lowpass(a0, a0 + int(0.15 * sr), 12000, 900, steps=4)
                lowpass(a0 + int(0.15 * sr), b1, 900, 900, steps=3)
                out[a0:b1] *= 0.7
                done = ("pulled back", at, b1 / sr)
                busy = b1 / sr - 0.01
        elif kind == "back":
            if hit(at, 1.25):
                done = ("slam back in", at, at + 0.6)
        elif kind == "elites":                           # a riser into the next bar, landing with an impact
            land = grid_after(at + 0.05, 4 * period)
            if land - at < 2 * period:
                land += 4 * period
            rs = routes._callout(A, "riser", 2 * 4 * period)
            if rs is not None and int(land * sr) + 1 <= n:
                m = min(len(rs), int((land - at) * sr))
                b0 = int(land * sr) - m
                out[b0:b0 + m] += (1.0 * rs[-m:]).astype(out.dtype)
            hit(land, 1.4 if strength >= 3 else 1.2)
            done = ("riser + impact", at, land + 0.6)
        elif kind == "threat":
            land = grid_after(at + 0.05, 4 * period)
            rs = routes._callout(A, "riser", 2 * 4 * period)
            if rs is not None:
                m = min(len(rs), int((land - tk) * sr))
                b0 = int(land * sr) - m
                if m > int(0.5 * sr) and b0 >= a0 - int(half * sr) and int(land * sr) <= n:
                    out[b0:b0 + m] += (0.9 * rs[-m:]).astype(out.dtype)
                    done = ("riser", b0 / sr, land)
        elif kind == "downed":
            # 2026-12-07 user: the record-slowdown "tape stop" sounded satirical - a deep muffle opening over 2 bars instead
            e1 = min(n, a0 + int(8 * period * sr))
            lowpass(a0, a0 + int(2 * period * sr), 350, 350, steps=2)
            lowpass(a0 + int(2 * period * sr), e1, 350, 14000)
            done = ("muffled (down)", at, at + 8 * period)
        if done:
            lanes.append({"name": done[0], "t0": round(done[1], 2), "t1": round(done[2], 2), "why": label})
            marks.append(round(at, 2))
            nre += 1
            busy = max(busy, at + half)
    if not nre and not cut_marks:
        return None
    a_ = np.abs(out)
    over = a_ > 0.9
    if over.any():
        out[over] = (np.sign(out[over]) * (0.9 + 0.1 * np.tanh((a_[over] - 0.9) / 0.1))).astype(out.dtype)
    return out.astype(np.float32), sorted(marks), lanes, nre


def _dj_chain(by, A, posT, rows, i, rng):
    """A DJ inside one song: layered jumps to its fight parts when the crowd surges, to its breakdown / calm parts
    when it's cleared (>= 6 s apart). Returns (audio, [change times], [names]) or None."""
    from . import routes
    from .states import StateDirector, role_of
    sr = routes.SR
    c, pk = _crowd_curve(rows, i)
    y = routes._take(routes._audio(A), posT - PRE_S, PRE_S + POST_S).copy()
    T, base_pos, t0 = A, posT - PRE_S, 0.0             # T at clip time t is at base_pos + (t - t0)
    reg, last, marks, names, spans = None, -1e9, [], [], []
    for k in range(int(PRE_S / STEP), len(c)):
        t = k * STEP
        hi = c[k] >= max(8, 0.5 * pk[k])
        lo = c[k] <= max(3, 0.3 * pk[k])
        reg = "hi" if hi else "lo" if lo else reg       # react to a mismatch, not just a change (the song's own
        if reg is None or t < PRE_S or t - last < 6.0 or t > PRE_S + POST_S - 6:   # breakdown under a full horde)
            continue
        new = reg
        pos = base_pos + (t - t0)
        cur = role_of(T.segment_at(pos))
        fight = cur in ("skirmish", "horde", "peak")
        if (new == "hi") == fight:
            continue
        want = ("skirmish", "horde", "peak") if new == "hi" else ("bridge", "explore")
        s = _seg_of_role(T, want, pos, min_len=6.0)
        if s is None:
            continue
        land = StateDirector._land(T, s)
        # 2026-12-05 ratings: DJ jumps on a 2-bar fallback or an unlocked blend lost 4 of 6 ("better transition
        # possible"); only the beat-locked layered blend won. No locked blend here -> no jump.
        b = _best_blend(by, T, pos, T, land, rng, rising=new == "hi", unlocked_ok=False)
        if not b or "not beat-locked" in b[3]:
            continue
        style, t_in, at, name = b
        y2, ch2, r2 = _move(by, T, pos, T, t_in, style, at=at)
        kk = int(t * sr)
        tail = y2[int(PRE_S * sr):int(PRE_S * sr) + len(y) - kk]
        y = np.concatenate([y[:kk], tail])
        ch_abs = t + (ch2 - PRE_S)
        base_pos, t0 = t_in, ch_abs
        marks.append(round(ch_abs, 2)); names.append(f"{'up' if new == 'hi' else 'down'}: {name}")
        if spans and spans[-1]["t1"] is None:
            spans[-1]["t1"] = round(t, 2)
        spans.append({"name": "blend", "t0": round(t, 2), "t1": round(max(ch_abs, t + 0.3), 2)})      # trainer lanes
        spans.append({"name": "fight part" if new == "hi" else "calm part", "t0": round(ch_abs, 2), "t1": None})
        last = t
    if not marks:
        return None
    if len(y) < int((PRE_S + POST_S) * sr):
        y = np.concatenate([y, np.zeros((int((PRE_S + POST_S) * sr) - len(y), y.shape[1]), y.dtype)])
    return y, marks, names, spans


def _surge(rows, i):
    """2026-12-05 (user: a breakdown, then 5 s later you're in a horde and the clip never picks up): clip time of the
    next wave inside the clip - the crowd within 20 m climbing to max(5, now + 4) - or None."""
    base = rows[i]["foe20"]
    thr = max(5.0, base + 4.0)
    n = int(POST_S / STEP)
    for j in range(i + 1, min(len(rows), i + n)):
        if rows[j]["foe20"] >= thr and rows[j - 1]["foe20"] < thr:
            return PRE_S + (rows[j]["t"] - rows[i]["t"])
    return None


def _follow(o, rows, i, A, posT, by):
    """Each option is the mod's whole response over the clip, not one move: if it put the music somewhere calm and the
    next wave hits inside the clip, the mod comes back in on a fight part (punch on the beat), as the live director does."""
    from . import routes
    from .states import StateDirector, role_of
    label, y, ch, route = o
    kind = route.get("kind")
    if kind in ("rest", "silent", "microlull_strip", "stems_follow", "stems_remix", "stems_remix_bold", "cutmix", "dj", "live", "learned", "learned_live", "learned_long"):
        return o                                      # (the strip already comes back with the wave)
    ret = _surge(rows, i)
    if ret is None or ret > PRE_S + POST_S - 3.0 or (ch is not None and ret < ch + 2.0):
        return o
    steps = route.get("steps") or []
    if steps and ch is not None:
        T, pos = by.get(steps[-1]["b"]), float(steps[-1]["t_in"]) + (ret - ch)
    else:
        T, pos = A, posT - PRE_S + ret
    if T is None or role_of(T.segment_at(pos)) not in CALM_ROLES:
        return o                                      # already in a fight part when the wave hits
    s = _seg_of_role(T, ("skirmish", "horde", "peak"), pos)
    if s is None:
        return o
    sr = routes.SR
    y2, ch2, r2 = _move(by, T, pos, T, StateDirector._land(T, s), "punch", at=T.beat_after(pos + 0.05))
    k = int(ret * sr)
    if k >= len(y):
        return o
    tail = y2[int(PRE_S * sr):int(PRE_S * sr) + len(y) - k]
    yy = np.concatenate([y[:k], tail])
    if len(yy) < len(y):
        yy = np.concatenate([yy, np.zeros((len(y) - len(yy), y.shape[1]), y.dtype)])
    back = ret + (ch2 - PRE_S)
    return (f"{label}, then back into a fight part when the wave hits ({back - PRE_S:.0f} s in)", yy, ch,
            dict(route, follow={"at": round(back, 2), "b": T.title, "t_in": r2["steps"][0]["t_in"], "style": "punch"}))


def _headline(kind, x, R, rows, i):
    if kind == "microlull":
        return f"You've cut the crowd down: {x['peak']:.0f} -> {int(R['foe20'])} enemies within 20 m, the next wave {x['back']:.0f} s later"
    if kind == "window":
        hs = _hits(rows, i)
        seg = rows[i - int(PRE_S / STEP):i + int(POST_S / STEP)]
        lo, hi = min(r["foe20"] for r in seg), max(r["foe20"] for r in seg)
        what = ", ".join(dict.fromkeys(lb for t_, _k, _s, lb in hs if t_ >= PRE_S)) or "nothing sudden"
        h = f"30 s of the mission (crowd {lo:.0f}-{hi:.0f} within 20 m): {what}"
        if R.get("random_pos"):
            h += f" - song dropped in at {int(R['pos'] // 60)}:{int(R['pos'] % 60):02d}"
        return h
    if kind == "swing":
        h = f"30 s of fighting, the crowd swings between {x['lo']:.0f} and {x['hi']:.0f} enemies within 20 m"
        if R.get("random_pos"):
            h += f" - song dropped in at a random spot ({int(R['pos'] // 60)}:{int(R['pos'] % 60):02d})"
        return h
    if kind == "breakdown":
        return f"Mid-fight, the song heads into its {x.get('next', 'breakdown')} ({int(R['foe20'])} enemies within 20 m)"
    n = int(R["foe20"])
    near = ("nobody near" if R["p"] < 0.15 else f"{n} {'enemy' if n == 1 else 'enemies'} within 20 m" if n
            else "enemies further out")
    quiet = R["t"] - next((r["t"] for r in reversed(rows[:i]) if r["dir"] in FIGHTS), rows[0]["t"])
    if kind == "lull":
        return f"{x['from'].capitalize()} just ended, {near}"
    if kind == "rest_start":
        return f"Calm for {quiet:.0f} s, {near}" if x.get("why") != "mission start" else "Dropped into the mission, nobody near"
    if kind == "rest_end":
        why = {"fight": "a fight starts", "objective": "an objective starts", "enemies": "enemies closing in", "long enough": "nothing happened"}
        return f"Music resting for {x.get('quiet', 0):.0f} s, then {why.get(x.get('why'), x.get('why'))}"
    if kind == "approach":
        eta = R["eta5"]
        return f"Calm, enemies closing in ({'5 arrive in ~%.0f s' % eta if eta < 30 else near})"
    if kind == "boss":
        return "A boss appears"
    if kind == "objective":
        return f"Objective starts: {str(x.get('name', '')).replace('_', ' ')}"
    return f"{'Horde' if x.get('to') == 'horde' else 'Fight'} starts, {near}"


def _strip(rows, i, vo):
    return _strip_of(rows, i, vo, _hits)


def _darktide_running() -> bool:
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", "if (Get-Process Darktide -ErrorAction SilentlyContinue) {'on'}"],
                           capture_output=True, text=True, timeout=15)
        return "on" in r.stdout
    except Exception:
        return False


def _wait_for_game():
    while _darktide_running():
        print("Darktide is running - waiting (never render while you play)", flush=True)
        time.sleep(60)


STATUS = os.path.join(REV, "ab", "render_status.json")


def _status(**kw):
    """2026-12-05 (user: show on the page whether stuff is rendering and its ETA). A batch can be several
    `make` runs: RENDER_TOTAL / RENDER_T0 (epoch) in the environment span them."""
    total = int(os.environ.get("RENDER_TOTAL", "0") or 0) or kw.pop("n", 0)
    t0 = float(os.environ.get("RENDER_T0", "0") or 0) or kw.pop("t0", time.time())
    kw.pop("n", None); kw.pop("t0", None)
    try:
        q = json.load(open(QUEUE, encoding="utf-8"))
        done = sum(1 for x in q if time.mktime(time.strptime(x.get("made", "2000-01-01T00:00:00"), "%Y-%m-%dT%H:%M:%S")) >= t0 - 1)
    except Exception:
        done = 0
    now = time.time()
    per = (now - t0) / done if done else 180.0
    st = {"running": kw.pop("running", True), "total": total, "done": done, "started": t0, "updated": now,
          "eta_s": round(max(0.0, per * (total - done))), "per_set_s": round(per), **kw}
    tmp = STATUS + ".tmp"
    try:
        json.dump(st, open(tmp, "w", encoding="utf-8"))
        os.replace(tmp, STATUS)
    except Exception:
        pass


def _videos() -> dict:
    """{recording basename: [{video, vt0, dur}]} - review/ab/videos.json (hand-aligned, fixed) plus OBS recordings
    that logged their game clock (recordings/obs.jsonl "vt0", since 2026-12-05), matched to the recording whose
    game clock started at the same wall time. 2026-12-05 user: no more passing video arguments by hand."""
    path = os.path.join(REV, "ab", "videos.json")
    out = {k: list(v) for k, v in (json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}).items()
           if not k.startswith("_")}
    known = {e["video"] for v in out.values() for e in v}
    obs_log = os.path.join(HERE, "recordings", "obs.jsonl")
    if not os.path.exists(obs_log):
        return out
    recs = []
    for f in glob.glob(os.path.join(HERE, "recordings", "darktide_*.jsonl")):
        try:
            with open(f, "rb") as fh:
                fh.seek(max(0, os.path.getsize(f) - 4000))
                last = json.loads(fh.read().decode("utf-8", "ignore").strip().splitlines()[-1])
            recs.append((os.path.basename(f), os.path.getmtime(f) - float(last["t"])))
        except Exception:
            pass
    for line in open(obs_log, encoding="utf-8"):
        try:
            o = json.loads(line)
        except Exception:
            continue
        if o.get("vt0") is None or not o.get("file") or o["file"] in known or not os.path.exists(o["file"]):
            continue
        wall0 = o["start"] - o["vt0"]
        best = min(recs, key=lambda r: abs(r[1] - wall0), default=None)
        if best and abs(best[1] - wall0) < 900:
            out.setdefault(best[0], []).append({"video": o["file"], "vt0": o["vt0"], "dur": o["end"] - o["start"]})
    return out


def _video_at(vids: dict, rec: str, t: float):
    for e in vids.get(rec, []):
        if e["vt0"] + PRE_S <= t <= e["vt0"] + e["dur"] - POST_S:
            return e
    return None


def _cut_video(src: str, start: float, out_rel: str):
    """2026-12-05: the set's 30 s of footage, cut on the GPU (NVENC: ~4 s, next to no CPU). Seeking the 32 Mbps
    OBS original in the page was too slow (a keyframe every 8 s). Falls back to the original at a timecode.
    Returns (video url, start offset within it)."""
    from urllib.parse import quote
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
                        "-ss", f"{start:.2f}", "-i", src, "-t", f"{PRE_S + POST_S:.2f}", "-vf", "scale_cuda=1280:-2",
                        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "30", "-c:a", "aac", "-b:a", "128k",
                        "-movflags", "+faststart", os.path.join(REV, out_rel)], capture_output=True, text=True)
    if r.returncode == 0:
        return out_rel, None
    print("   GPU video cut failed, using the original at a timecode:", r.stderr[-160:], flush=True)
    return "/src_video?f=" + quote(src), round(start, 2)


RANDOM_SWING = os.environ.get("MOMENT_RANDOM_SWING", "1") != "0"


def _steady(cand) -> bool:
    f, rows, plays, vo, i, x = cand
    R = rows[i]
    try:
        from . import grid
        return R["track"] is not None and grid.ok(R["track"], R["pos"] - PRE_S, R["pos"] + POST_S)
    except Exception:
        return True


DIFF_WIN, DIFF_AUDIBLE_DB = 0.25, -15.0


def _diff(y, ref, sr):
    """2026-12-05 user: how different does this option actually sound from just keeping the song going?
    Per 0.25 s: level of (option - keep) relative to keep, in dB (-60 = identical, 0 = as loud as the song itself).
    pct = share of the clip where the difference is audible (> -15 dB). None for the keep option itself."""
    if ref is None or y is ref:
        return None
    n = min(len(y), len(ref))
    w = int(DIFF_WIN * sr)
    k = n // w
    if k == 0:
        return None
    d = (y[:k * w] - ref[:k * w]).reshape(k, w, -1)
    r = ref[:k * w].reshape(k, w, -1)
    db = 10 * np.log10(((d ** 2).mean(axis=(1, 2)) + 1e-10) / ((r ** 2).mean(axis=(1, 2)) + 1e-8))
    db = np.clip(db, -60, 6)
    return {"pct": round(float((db > DIFF_AUDIBLE_DB).mean() * 100), 1), "db": [round(float(v), 1) for v in db],
            "win": DIFF_WIN}


def make(n=10, playlist="Darktide II", seed=None, src=None, video=None, vt0=None, redo=False):
    """src: only this recording; video + vt0: gameplay footage whose frame 0 is game time vt0 -
    moments must fall inside it, and each set gets its 30 s of footage (with the game's own sound)."""
    from . import grid, routes
    from .library import Library
    # 2026-12-06 user: renders "using far too many system resources". sklearn's OpenMP spun up every core for
    # each one-row prediction; cap it to 2 threads and run at below-normal priority so the PC stays usable.
    os.environ.setdefault("OMP_NUM_THREADS", "2")     # before sklearn's OpenMP loads
    try:
        import threadpoolctl
        threadpoolctl.threadpool_limits(2)
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass
    from .playlists import all_playlists
    from .profile import Profile
    t_start = time.time()
    _status(n=n, t0=t_start, step=f"waiting for the game to close" if _darktide_running() else f"loading {playlist}")
    _wait_for_game()
    _status(n=n, t0=t_start, step=f"loading {playlist}")
    lib = Library.build(all_playlists()[playlist], os.path.join(HERE, "cache"), progress=lambda m: None, backfill=False, cached_only=True)
    for t in lib.tracks:
        try:
            grid.fits(t)
        except Exception:
            pass
    if playlist == "Video Games":     # 2026-12-05 user: only the intense video game songs (the rest is chill)
        from .style_pass import calm_lean   # + not mostly ambient/orchestral by style (Forgotten Battlefield, set 2 12-05)
        lib.tracks = [t for t in lib.tracks if _fight_ready(t) and not calm_lean(t.path)]
    by = {t.title: t for t in lib.tracks}
    prof = Profile.load(os.path.join(HERE, "profiles", "darktide.json"))
    rng = random.Random(seed if seed is not None else int(time.time()))
    # unique recordings, newest first (the same session is often archived twice)
    files, seen = [], set()
    vt1 = None
    vids = {} if video else _videos()          # no --video: every set gets footage from videos.json / OBS by itself
    if video:
        import subprocess
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video],
                                   capture_output=True, text=True).stdout.strip())
        vt1 = vt0 + dur
    for f in ([src] if src else sorted(glob.glob(os.path.join(HERE, "recordings", "darktide_*.jsonl")), reverse=True)):
        if not video and os.path.basename(f) not in vids:
            continue                                     # no gameplay video for this recording (checked before parsing GBs)
        ev = _events(f)
        sig = tuple((round(t), e.data.get("value")) for t, e in ev if e.kind == "state" and e.data.get("group") == "music_combat")[:30]
        if not ev or sig in seen or not any(e.kind == "param" and e.data.get("name") == "foe_20" for _, e in ev[:20000]):
            continue                                     # (older recordings have no enemy readings - skip them)
        seen.add(sig)
        files.append(f)
    done_q = json.load(open(QUEUE, encoding="utf-8")) if os.path.exists(QUEUE) else []
    used = {(q.get("src"), round(q.get("game_t", 0))) for q in done_q}
    want = ["microlull", "breakdown", "approach", "rest_end", "boss", "lull", "fight", "microlull", "breakdown", "objective"]
    import collections as _co
    try:                          # 2026-12-05 user: "they've come up so many times" - a moment rated twice is done
        _rated = _co.Counter((a["moment"].get("src"), round(a["moment"].get("game_t", 0))) for a in
                             json.load(open(os.path.join(REV, "ab", "answers.json"), encoding="utf-8")) if a.get("kind") == "moment")
    except Exception:
        _rated = _co.Counter()
    if redo:     # 2026-12-03: the director changed - the same recorded moments again, as it plays them now
        used = {k for k, v in _rated.items() if v >= 2}
        want = ["microlull", "breakdown", "approach", "rest_end", "boss", "lull", "fight", "microlull", "breakdown", "objective"]
    # 2026-12-06 user: "it should be reacting to the whole gameplay ... constantly", not a few picked moments.
    # Default: back-to-back 30 s windows of the recorded footage (kind "window"). MOMENT_KINDS=... for the old kinds.
    want = ["window"]
    if os.environ.get("MOMENT_KINDS"):
        want = os.environ["MOMENT_KINDS"].split(",")
    cands = {}
    # 2026-12-06 user: "renders seem to be taking way longer" - window mode replayed every mission of 8 recordings
    # (~15 min a set). Shuffle the recordings and stop once there are plenty of windows to pick from.
    if "window" in want:
        files = files[:8]
        rng.shuffle(files)
    for f in files[:8]:
        for span in _missions(_events(f)):
            print(f"replaying {os.path.basename(f)} {span[0]:.0f}-{span[1]:.0f}", flush=True)
            _status(n=n, t0=t_start, step=f"replaying the mission to find moments ({playlist})")
            rows, plays, switches, vo = replay(f, span, lib, prof)
            for kind, i, x in _find(rows, plays, switches):
                if vt1 is not None and not (vt0 + PRE_S <= rows[i]["t"] <= vt1 - POST_S):
                    continue
                if not video and _video_at(vids, os.path.basename(f), rows[i]["t"]) is None:
                    continue
                if (os.path.basename(f), round(rows[i]["t"])) not in used:
                    cands.setdefault(kind, []).append((f, rows, plays, vo, i, x))
            if "window" in want:                 # tile the footage: every 30 s of it is a set
                w_ = int((PRE_S + POST_S) / STEP)
                for i in range(int(PRE_S / STEP) + 1, len(rows) - int(POST_S / STEP) - 1, w_):
                    t_ = rows[i]["t"]
                    if (os.path.basename(f), round(t_)) in used:
                        continue
                    if not video and _video_at(vids, os.path.basename(f), t_) is None:
                        continue
                    if vt1 is not None and not (vt0 + PRE_S <= t_ <= vt1 - POST_S):
                        continue
                    seg_ = rows[i - int(PRE_S / STEP):i + int(POST_S / STEP)]
                    if max(r["foe20"] for r in seg_) < 3 and not _hits(rows, i):
                        continue                         # nobody around, nothing happening: nothing to react to
                    cands.setdefault("window", []).append((f, rows, plays, vo, i, {}))
            if "window" not in want and all(len(cands.get(k, [])) >= 2 for k in set(want)):
                break
            if "window" in want and len(cands.get("window", [])) >= 4 * n:
                break
        if "window" not in want and all(len(cands.get(k, [])) >= 2 for k in set(want)):
            break
        if "window" in want and len(cands.get("window", [])) >= 4 * n:
            break
    print("candidates:", {k: len(v) for k, v in cands.items()}, flush=True)
    picks, order = [], want + ([] if os.environ.get("MOMENT_KINDS") or "window" in want else [k for k in cands if k not in want])
    for kind in order * (n if order == ["window"] else 3):
        if len(picks) >= n:
            break
        pool = [c for c in cands.get(kind, []) if all(c is not p[1] for p in picks)
                and (kind != "swing" or RANDOM_SWING or _steady(c))      # the remix needs a steady beat to lock to
                and (kind == "window" or all(c[1][c[4]]["track"] is not p[1][1][p[1][4]]["track"] for p in picks))]   # one set per song (Path of Trust x5)
        if pool:
            picks.append((kind, rng.choice(pool)))
    os.makedirs(os.path.join(REV, CLIPS), exist_ok=True)
    new = []
    for kind, (f, rows, plays, vo, i, x) in picks:
        _status(n=n, t0=t_start, step=f"rendering a '{kind}' set ({playlist})")
        _wait_for_game()
        R = rows[i]
        if kind in ("swing", "window") and RANDOM_SWING:
            # 2026-12-05 user: "awfully convenient" - the replayed director has already settled on a fight part by the
            # time a swing happens. Drop a random fight-ready song in at a random position and react from there.
            pool_ = [t for t in by.values() if _fight_ready(t) and t.duration > PRE_S + POST_S + 20]
            if pool_:
                A_ = rng.choice(pool_)
                R = dict(R, track=A_, pos=round(rng.uniform(PRE_S + 5, A_.duration - POST_S - 5), 2), random_pos=True)
                rows = list(rows)
                rows[i] = R
        qid = f"M{int(time.time() * 1000) % 10**10}_{kind}"
        try:
            opts = _options(kind, x, rows, i, plays, by)
        except Exception as e:
            print("   options failed:", kind, repr(e)[:200], flush=True)
            continue
        if len(opts) < 2:
            continue
        sr = routes.SR
        gain, wet = _gain_curve(rows, i, int((PRE_S + POST_S) * sr), sr)
        clips, changes, labels, recs, lanes = [], [], [], [], []
        ref = next((o[1] for o in opts if o[3].get("kind") == "keep"), None)
        diffs = [_diff(y, ref, sr) for (_l, y, _c, _r) in opts]
        for k, (label, y, ch, route) in enumerate(opts):
            clip = f"{CLIPS}/{qid}_{k}.mp3"
            _write(_finish(y.astype(np.float32), gain, wet, sr), os.path.join(REV, clip), sr,
                   dict(route, moment=qid, option=label), [PRE_S] + ([round(ch, 2)] if ch is not None else [])
                   + ([route["follow"]["at"]] if route.get("follow") else []) + list(route.get("marks") or []))
            clips.append(clip); changes.append(None if ch is None else round(float(ch), 2)); labels.append(label)
            lanes.append(route.get("layers") or [])
            recs.append([PRE_S] + ([route["follow"]["at"]] if route.get("follow") else []) + list(route.get("marks") or []))
        vclip = None
        e = {"video": video, "vt0": vt0} if video else _video_at(vids, os.path.basename(f), R["t"])
        vt_in = None
        if e:
            vclip, vt_in = _cut_video(e["video"], R["t"] - PRE_S - e["vt0"], f"{CLIPS}/{qid}.mp4")
        strip = f"{CLIPS}/{qid}_strip.json"
        json.dump(_strip(rows, i, vo), open(os.path.join(REV, strip), "w", encoding="utf-8"))
        q = {"id": qid, "kind": "moment", "moment_kind": kind, "headline": _headline(kind, x, R, rows, i),
             "song": R["track"].title, "pos": round(R["pos"], 2), "src": os.path.basename(f), "game_t": round(R["t"], 1),
             "state": {"game": R["game"], "director": R["dir"], "rest": R["rest"], "presence": round(R["p"], 2),
                       "foe20": R["foe20"], "eta5": R["eta5"]},
             "options": [{"label": lb} for lb in labels], "clips": clips, "changes": changes,
             "seams": recs, "layers": lanes, "diff": diffs, "strip": strip, "video": vclip, "video_t0": vt_in, "code": routes.CODE, "made": time.strftime("%Y-%m-%dT%H:%M:%S")}
        try:
            q["blends"] = blend_spans(by, q)
        except Exception as e:
            print("   blend spans failed:", repr(e)[:160], flush=True)
        new.append(q)
        print(f"   {qid}: {q['headline']}  ({len(clips)} options)", flush=True)
        cur = json.load(open(QUEUE, encoding="utf-8")) if os.path.exists(QUEUE) else []
        tmp = QUEUE + ".tmp"
        json.dump(cur + [q], open(tmp, "w", encoding="utf-8"), indent=1)
        os.replace(tmp, QUEUE)
        _status(n=n, t0=t_start, step="next set")
    _status(n=n, t0=t_start, step="batch part done")
    if not os.environ.get("RENDER_TOTAL") or int(os.environ.get("RENDER_TOTAL")) <= 0:
        _status(n=n, t0=t_start, running=False, step="idle")
    return new


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "make":
        a = sys.argv[2:]
        kw = {}
        if "--redo" in a:
            a.remove("--redo"); kw["redo"] = True
        for flag in ("--src", "--video", "--vt0"):
            if flag in a:
                j = a.index(flag); kw[flag[2:]] = float(a[j + 1]) if flag == "--vt0" else a[j + 1]; del a[j:j + 2]
        got = make(int(a[0]) if a else 10, a[1] if len(a) > 1 else "Darktide II", **kw)
        print(len(got), "moments queued")
    elif len(sys.argv) > 1 and sys.argv[1] == "idle":      # end of a multi-run batch
        _status(running=False, step="idle")
