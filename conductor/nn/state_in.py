"""What the Conductor net has playing and what it already did, as inputs and as moves (training fix 2026-12-19, plan B2-B4).

Until now the net saw the song and its position only. It could not see that it had taken the drums out, that a "music out"
move of its own still had 20 s to run, or that it had answered this moment a second ago; and once a level move ran it had
no move to end it. Three switches, all off by default (a net trained without them plays exactly as before):

  CONDUCTOR_STATE_IN=1    NF more inputs per tick (COLS): the levels of drums / bass / melody, which of its moves is
                          running and for how long, its hits, the game moments of the last seconds, whether the current
                          one is answered, how young the mission is. The moves on offer are rendered from that state: a
                          moment inside a "music out" is heard silent, and a move the player cannot start while another
                          runs becomes a "stays" row (as the live director already refuses it).
  CONDUCTOR_MUSIC_BACK=1  one more move, last in the list: "music back on the next bar". On offer whenever a level move
                          is running or everything is down. Needs STATE_IN (without it the move is off and BAD is
                          set: a training run stops on that, the game plays on and says so in its log).
  CONDUCTOR_JUMP_BLEND=1  a jump point to another part of the song is built by the normal blend builder at its shortest
                          (a 1-bar crossfade), in training and in the game. A loop inside one part keeps its quick fade.

`fields()` is the only place the state is put together: the live director calls it (net_director.state_fields) and
training reads what a rollout stored from that same call, so the two cannot drift. Nothing here decides anything: these
are inputs and moves; the net scores them.

Times: "game" = the director's clock (seconds), "clip" = seconds inside the 38.4 s strip with the decision at DEC.
"""
from __future__ import annotations

import os
import sys

import numpy as np

ON = os.environ.get("CONDUCTOR_STATE_IN", "0") == "1"
MUSIC_BACK = os.environ.get("CONDUCTOR_MUSIC_BACK", "0") == "1"
JUMP_BLEND = os.environ.get("CONDUCTOR_JUMP_BLEND", "0") == "1"
# Music back is offered from the state, so it cannot be on without CONDUCTOR_STATE_IN. A training run stops on this
# (conductor_net.run; nn/preflight.py refuses such a switch file). The game must not lose its music over a bad switch
# file - the app does not guard the director's tick - so here the move is switched off and the log says so.
BAD = MUSIC_BACK and not ON
if BAD:
    MUSIC_BACK = False
    print("Conductor: CONDUCTOR_MUSIC_BACK=1 without CONDUCTOR_STATE_IN=1 - the music-back move is OFF (set both, or neither)",
          file=sys.stderr, flush=True)
N_BACK = 1 if MUSIC_BACK else 0
KINDS = ("remix", "rest", "blend", "insert")          # its own moves that run for a while (rest = "music out")
BACK_NAME = "music back on the next bar"
COLS = ("drums down", "bass down", "melody down",                                  # 0-2: 1 - level, past as it was, future as scheduled
        "remix running", "music out running", "blend running", "insert running",   # 3-6: a move of that kind covers the tick
        "move left",                                                               # 7: seconds left in the running move / LEFT_S
        "own hit",                                                                 # 8: a hit / insert of its own on this tick
        "hit recency",                                                             # 9: 1 at its last hit, 0 from HIT_S s on
        "moment major", "moment medium", "moment minor",                           # 10-12: a game moment on this tick
        "moment answered",                                                         # 13: the current moment already has its answer
        "mission start")                                                           # 14: 1 as the mission starts, 0 from START_S s on
NF = len(COLS) if ON else 0
PAST_ONLY = tuple(range(7, len(COLS)))               # zero after the decision tick (0-6 run on: what is scheduled)
STEMS = ("drums", "bass", "top")                     # the lanes, as the renderer names them (top = melody)
LEFT_S, HIT_S, START_S = 40.0, 30.0, 60.0
MAX_KNOTS = 24
FULL = 0.95                                          # a level this high is the whole song (docs/goals.md G1: "below 0.95")
NOW_TOL = 0.3                                        # s: a move this shortly before a moment still answers it
SYNTH = float(os.environ.get("CONDUCTOR_STATE_SYNTH", "0") or 0)   # training: share of recorded moments given a made-up hit history


# ── small piecewise-linear helpers: a lane is [(clip t, level)], sorted ──────────────────────────────────────────────
def _val(pts, t: float) -> float:
    if not pts:
        return 1.0
    return float(np.interp(t, [p[0] for p in pts], [p[1] for p in pts]))


def _mul(a, b):
    """The product of two lanes (None = 1 everywhere), on the knots of both."""
    if not a:
        return list(b) if b else None
    if not b:
        return list(a)
    ts = sorted({float(p[0]) for p in a} | {float(p[0]) for p in b})
    return [(t, _val(a, t) * _val(b, t)) for t in ts]


def _until(a, t: float, then=None):
    """Lane a up to clip time t, then lane `then` (None: full): within 0.05 s the level goes from where the state left it
    to what `then` holds there, and follows `then` from that point on."""
    out = [(float(x), float(v)) for x, v in (a or [(-1e5, 1.0)]) if x < t] + [(float(t), _val(a, t))]
    then = then or [(-1e5, 1.0), (1e5, 1.0)]
    out.append((float(t) + 0.05, _val(then, float(t) + 0.05)))
    out += [(float(x), float(v)) for x, v in then if x > t + 0.05]
    if out[-1][0] < 1e5:
        out.append((1e5, out[-1][1]))
    return out


def _thin(pts, n: int = MAX_KNOTS):
    """At most n knots: the first, the last, and the others evenly taken."""
    if len(pts) <= n:
        return pts
    keep = sorted(set(np.linspace(0, len(pts) - 1, n).round().astype(int).tolist()))
    return [pts[i] for i in keep]


# ── the state, from the director's own bookkeeping ───────────────────────────────────────────────────────────────────
def fields(now: float, ht=(), hlv=(), runs=(), accs=(), busy_until: float = 0.0, last_move: float = -1e9,
           last_accent: float = -1e9, t0=None, dec: float = 10.0, span: float = 38.4) -> dict:
    """The state fields of a moment whose decision is at game time `now`.
    ht, hlv   past levels: game times and (drums, bass, melody) as the player had them (the director's rows)
    runs      its own moves [(kind, t0, t1, sched)] in game time; sched = [(t, drums, bass, melody, fade s)] the levels a
              level move still sets, or None
    accs      game times of its hits / inserts
    Returns {"lanes", "runs", "acc", "busy", "busy_left", "since_move", "since_accent", "mis_s"}: lanes {stem: [(clip t,
    level)]} or None when everything is at full; runs [(kind, clip t0, clip t1)] inside the strip; acc clip times of the
    last `dec` s."""
    ct = lambda t: dec + (float(t) - float(now))
    full = lambda v: 1.0 if v is None or float(v) >= FULL else max(0.0, float(v))
    past = [(ct(t), tuple(full(v) for v in lv)) for t, lv in zip(ht, hlv) if now - dec - 0.5 <= t <= now + 1e-6]
    cur = past[-1][1] if past else (1.0, 1.0, 1.0)
    fut = []                                              # (clip t, levels, fade): what is still scheduled, by time
    for r in runs:
        for p in (r[3] if len(r) > 3 and r[3] else ()):
            if p[0] > now:
                fut.append((ct(p[0]), tuple(full(v) for v in p[1:4]), float(p[4]) if len(p) > 4 else 0.05))
    fut.sort(key=lambda x: x[0])
    lanes = {}
    for i, s in enumerate(STEMS):
        pts, was = [], None
        for t, lv in past:
            if was is None:
                pts.append((-1e5, lv[i]))
            elif abs(lv[i] - was) > 1e-3:
                pts += [(t - 0.2, was), (t, lv[i])]       # it changed between two rows (0.2 s apart)
            was = lv[i]
        if not pts:
            pts, was = [(-1e5, cur[i])], cur[i]
        pts.append((dec, was))
        for t, lv, fade in fut:
            if abs(lv[i] - was) > 1e-3:
                pts += [(max(t, dec), was), (max(t, dec) + max(0.02, fade), lv[i])]
                was = lv[i]
        pts.append((1e5, was))
        lanes[s] = _thin([(float(a), float(b)) for a, b in pts])
    if all(v >= 1.0 - 1e-6 for p in lanes.values() for _, v in p):
        lanes = None
    rr = [(str(r[0]), ct(r[1]), ct(r[2])) for r in runs if r[0] in KINDS and ct(r[2]) > 0.0 and ct(r[1]) < span]
    return {"lanes": lanes, "runs": rr, "acc": [ct(t) for t in accs if now - dec <= t <= now + 1e-6],
            "busy": bool(now < busy_until), "busy_left": max(0.0, float(busy_until) - float(now)),
            "since_move": float(now) - float(last_move), "since_accent": float(now) - float(last_accent),
            "mis_s": 1e9 if t0 is None else max(0.0, float(now) - float(t0))}


def synth(m: dict, since_accent: float, u: float, dec: float = 10.0) -> None:
    """Training, a recorded moment (no rollout state on it): the clean state - nothing answered yet - or, for a share
    CONDUCTOR_STATE_SYNTH of them (u = this moment's own uniform draw), a made-up hit `since_accent` s ago that the
    state inputs then show too."""
    if u < SYNTH:
        m["since_accent"] = float(since_accent)
        m["acc"] = [dec - float(since_accent)] if since_accent <= dec else []
    else:
        m["since_accent"] = 1e9


# ── the inputs ───────────────────────────────────────────────────────────────────────────────────────────────────────
def feats(m: dict, TMAX: int = 96, TICK: float = 0.4, DEC: float = 10.0) -> np.ndarray:
    """(TMAX, len(COLS)) float32 for one moment. A moment without state fields reads as the clean state: zeros, except the
    columns the game itself fills (moments, mission start) and the hit recency (m["since_accent"])."""
    out = np.zeros((TMAX, len(COLS)), np.float32)
    t = np.arange(TMAX) * TICK
    d = int(DEC / TICK)
    past = np.arange(TMAX) <= d
    lanes = m.get("lanes")
    if lanes:
        for i, s in enumerate(STEMS):
            p = lanes.get(s)
            if p:
                out[:, i] = 1.0 - np.clip(np.interp(t, [x[0] for x in p], [x[1] for x in p]), 0.0, 1.0)
    for kind, a, b in m.get("runs") or ():
        if kind in KINDS:
            on = (t >= a - 1e-6) & (t < b)
            out[on, 3 + KINDS.index(kind)] = 1.0
            out[:, 7] = np.maximum(out[:, 7], np.where(on & past, np.minimum(1.0, (b - t) / LEFT_S), 0.0))
    sa = float(m.get("since_accent", 1e9))
    hits = sorted([float(x) for x in m.get("acc") or () if x <= DEC + 1e-6] + ([DEC - sa] if sa < 1e8 else []))
    for x in hits:
        k = int(round(x / TICK))
        if 0 <= k <= d and x >= DEC - sa - 1e-6 and (m.get("acc") is not None or abs(x - (DEC - sa)) < 1e-6):
            out[k, 8] = 1.0
    if hits:
        h = np.asarray(hits)
        j = np.searchsorted(h, t + 1e-6, side="right") - 1
        out[:, 9] = np.where(j >= 0, np.clip(1.0 - (t - h[np.clip(j, 0, None)]) / HIT_S, 0.0, 1.0), 0.0)
    mo = m.get("mo") or ()
    for ago, _, tier in mo:
        k = int(round((DEC - float(ago)) / TICK))
        if 0 <= k <= d and tier in ("major", "medium", "minor"):
            out[k, 10 + ("major", "medium", "minor").index(tier)] = 1.0
    if mo:
        from .tiers import now_moment
        cur = now_moment(list(mo))
        back = min(sa, float(m.get("since_move", 1e9)))
        if cur is not None and back <= float(cur[0]) + NOW_TOL:
            out[t >= DEC - back - 1e-6, 13] = 1.0         # from the answer on
    ms = m.get("mis_s")
    if ms is not None and ms < 1e8:
        age = float(ms) - (DEC - t)                       # how old the mission was on each tick
        out[:, 14] = np.where(age >= 0.0, np.clip(1.0 - age / START_S, 0.0, 1.0), 0.0)
    out[~past, PAST_ONLY[0]:] = 0.0
    return out


def state_tensor(real: list, TMAX: int = 96, TICK: float = 0.4, DEC: float = 10.0, chunk: int = 8192):
    """feats() of every moment, (len(real), TMAX, NF) fp16 on the graphics card (built once per run, indexed per step)."""
    import torch
    out = torch.zeros(len(real), TMAX, len(COLS), dtype=torch.float16, device="cuda")
    for k in range(0, len(real), chunk):
        out[k:k + chunk] = torch.from_numpy(np.stack([feats(m, TMAX, TICK, DEC) for m in real[k:k + chunk]])).cuda().half()
    return out


# ── the moves ────────────────────────────────────────────────────────────────────────────────────────────────────────
def is_back(c) -> bool:
    """The music-back move itself (not its "stays" rows)."""
    return c[0] == BACK_NAME


def on_purpose(name: str) -> bool:
    """A join that nn/ahead.py made straight on purpose: "(~" and words. 2026-12-24: the song's own jump points carry "(~0.85)" and
    were taken for these too, so since pass 25 every one of them stayed a 0.15-0.3 s fade. Put right only with CONDUCTOR_BLEND_CTL
    (a net plays the moves it was trained with)."""
    import re
    from .. import routes
    return re.search(r"\(~(?!\d|free)", name) is not None if routes.BLEND_CTL else "(~" in name


def plain_jump(c) -> bool:
    """A jump point that plays as a plain quick fade (not built by the blend builder, not an empty slot)."""
    return c[6] == "jump point" and "[" not in c[0] and not c[0].endswith("stays)")


def insert_flag() -> bool:
    """CONDUCTOR_INSERT_OVER_BLEND=1 (read live, so a test can switch it): a short insert may play on top of a running blend."""
    return os.environ.get("CONDUCTOR_INSERT_OVER_BLEND", "0") == "1"


def insert_over_blend(m, dec: float = 10.0) -> bool:
    """The flag is on, one of its blends covers the decision tick (clip time `dec`) and no insert of its own does: an insert
    may be started now. m = the moment (its "runs": [(kind, clip t0, clip t1)], as fields() makes them)."""
    if not insert_flag() or not m:
        return False
    runs = m.get("runs") or ()
    return any(r[0] == "blend" and r[2] > dec for r in runs) and not any(r[0] == "insert" and r[2] > dec for r in runs)


def playable_busy(c, tiers: bool, m=None, dec: float = 10.0) -> bool:
    """May the player start this move while another one is still running? Doing nothing, a hit on top (a net that plays
    its own), "land now" (out of its running blend), and music back. The training rows (apply_state) ask here; the live
    director's filter (net_director._free) spells the same rule out in place (cache/nn/test_fix1219_b3_state.py, part d,
    holds the two together). CONDUCTOR_INSERT_OVER_BLEND=1 adds one thing: an insert while a blend runs (insert_over_blend)."""
    from . import conductor_net as CN
    if c[6] == "insert" and tiers and m is not None and insert_over_blend(m, dec):
        return True
    return c[6] == "keep" or c[6] in (("layer", CN.CUT_LABEL) if tiers else (CN.CUT_LABEL,)) or is_back(c)


def busy_ok(cands: list, tiers: bool, m=None, dec: float = 10.0) -> np.ndarray:
    return np.array([i == 0 or playable_busy(c, tiers, m, dec) for i, c in enumerate(cands)], bool)


def _own_line(s: dict, cur: dict) -> bool:
    """This segment is the playing song going on as it was (not a new part, not a piece laid on top)."""
    if s.get("key") != cur.get("key"):
        return False
    return abs(float(s["at"]) - (float(cur["at"]) + (float(s["t0"]) - float(cur["t0"])) * float(cur.get("rate", 1.0)))) < 0.05


def _with(s: dict, lanes: dict) -> dict:
    g = dict(s.get("gains") or {})
    for st in STEMS:
        v = _mul(g.get(st), lanes.get(st))
        if v:
            g[st] = v
    return dict(s, gains=g)


def apply_state(m: dict, cands: list) -> list:
    """The moves as they would sound from the state the music is really in. A clean moment (everything at full, no move
    running) returns the list untouched.
      - the state's levels lie on the playing song's own line: the timeline before the decision, and every segment that
        carries on from it. What a move brings in (a new part, a new song, a hit on top) is left as built;
      - a new level move sets the levels itself (the player's schedule is absolute): the state's up to its first point,
        its own from there;
      - while a move is running, every row the player could not start becomes "<kind> (a move is running, stays)" with
        the audio of doing nothing. Same list length, same labels."""
    lanes, busy = m.get("lanes"), bool(m.get("busy"))
    if not lanes and not busy:
        return cands
    from . import conductor_net as CN, tiers as TI
    DEC = CN.DEC
    cur, npre = m["cur"], len(m["pre"])
    out = []
    for c in cands:
        segs = c[1]
        if lanes:
            move = c[6] == "stem remix" and not c[0].endswith("stays)") and len(segs) > npre and not is_back(c)
            if move:                                          # a level move on the playing song: absolute from its first point
                own = segs[npre].get("gains") or {}
                first = [x for v in own.values() for x, _ in v if x > -1.0]
                t1 = max(DEC, min(first)) if first else DEC
                g = {st: _until(lanes.get(st), t1, own.get(st) or [(-1e5, 1.0), (1e5, 1.0)]) for st in STEMS}
                segs = [_with(s, lanes) for s in segs[:npre]] + [dict(segs[npre], gains=g)] + list(segs[npre + 1:])
            else:
                segs = [_with(s, lanes) if i < npre or _own_line(s, cur) else s for i, s in enumerate(segs)]
        out.append((c[0], segs) + tuple(c[2:]))
    if busy:
        keep = out[0]
        ok = busy_ok(out, TI.ON, m, DEC)
        out = [c if ok[i] or c[0].endswith("stays)") else
               (f"{c[6]} (a move is running, stays)", list(keep[1]), {"kind": "keep", "steps": [], "layers": []}, [0.0, DEC], DEC, None,
                c[6]) for i, c in enumerate(out)]
    return out


def back_move(m: dict, keep_c) -> tuple:
    """The "music back on the next bar" row. On offer when one of its level moves (music out, a remix) is running or
    waiting, or when drums, bass and melody are all at zero. Otherwise a "stays" row, so every moment has the same list.
    keep_c: the moment's "keep" row as it sounds from the state (apply_state)."""
    from . import conductor_net as CN
    DEC = CN.DEC
    stay = lambda why: (f"music back ({why}, stays)", list(keep_c[1]), {"kind": "keep", "steps": [], "layers": []}, [0.0, DEC], DEC,
                        None, "stem remix")
    lanes = m.get("lanes")
    run = next((r for r in m.get("runs") or () if r[0] in ("rest", "remix") and r[2] > DEC), None)
    down = bool(lanes) and all(_val(lanes.get(s), DEC) <= 0.01 for s in STEMS)
    if not lanes or (run is None and not down):
        return stay("nothing is down")
    meta_k, cur = CN._meta().get(m["key"]), m["cur"]
    tb = DEC + CN._next_db(meta_k, m["pdec"], 0.03) / float(cur.get("rate", 1.0))   # as players.open_levels: the next bar line
    bar = float(np.median(np.diff(meta_k["db"]))) if meta_k is not None and len(meta_k["db"]) > 8 else 2.0
    if all(_val(lanes.get(s), t) >= 0.99 for s in STEMS for t in (tb + min(bar, 2.0), tb + bar, 1e5)):
        return stay("already coming back")
    g = {s: _until(lanes.get(s), tb) for s in STEMS}
    segs = list(keep_c[1][:-1]) + [dict(keep_c[1][-1], gains=g)]
    return (BACK_NAME, segs, {"kind": "stems_follow", "steps": [], "layers": [{"name": "music back", "t0": tb, "t1": tb + bar}]},
            [0.0, tb], tb, None, "stem remix")


def jump_blend(m: dict, c, rng):
    """A jump point through the blend builder at its shortest: a 1-bar crossfade from the jump's own bar line
    (gpu_routes.join "xfade1"; it draws nothing from rng). A loop inside one part keeps the quick fade it has. Where the
    two beats cannot be locked the slot is a "stays" row."""
    if not plain_jump(c):
        return c
    from . import conductor_net as CN, gpu_routes as GR
    DEC = CN.DEC
    key, npre = m["key"], len(m["pre"])
    segs = c[1]
    st = GR.struct().get(key)
    if st is None or len(segs) < npre + 2:
        return c
    a0, b0 = segs[npre], segs[npre + 1]
    tc, to = float(a0["t1"]), float(b0["at"])
    frm = float(a0["at"]) + (tc - float(a0["t0"])) * float(a0.get("rate", 1.0))
    from .. import routes
    if routes.BLEND_CTL:                                      # 2026-12-24: part by part over 1-2 bars, one part may carry on
        import random
        import zlib
        r = random.Random(zlib.crc32(f"{m.get('src', key)}|{float(m['pdec']):.2f}|jump|{to:.2f}".encode()))
        n, plain = r.choice((1, 1, 2)), r.random() < 0.25      # one in four as it was, so the net can compare
        db = [float(d) for d in st["db"] if d > to + 0.3]
        if plain or tc - DEC < CN.AH.LP.LEAD_S or len(db) < n:   # (the player can't build a blend that soon)
            return c
        pre = [dict(s) for s in m["pre"]]
        q = GR.join(m["cur"], key, key, db[n - 1], tc, routes.short_sample(r, n), "lead", r)
        if q is None or not GR.is_lead(q[2]):
            return c
        w = c[0].split(" ", 2)
        return (f"{w[0]} {w[1]} [{q[2]}] {w[2]}" if len(w) == 3 else f"{c[0]} [{q[2]}]", pre + q[0],
                dict(CN._route_of(q[2], "lead", tc, q[1]), steps=[]), [0.0, q[1]], q[1], key, "jump point")
    pa, pb = GR.part_at(st, frm - 0.1), GR.part_at(st, to)
    if pa is not None and pb is not None and pa[0] == pb[0]:
        return c                                              # a loop of the part playing: the quick fade stays
    pre, cur = [dict(s) for s in m["pre"]], m["cur"]
    j = GR.join(cur, key, key, to, tc, "xfade1", "direct", rng)
    if j is None:
        return ("jump point (no 1-bar blend here, stays)", pre + [dict(cur, t1=1e4)], {"kind": "keep", "steps": [], "layers": []},
                [0.0, DEC], DEC, None, "jump point")
    w = c[0].split(" ", 2)
    name = f"{w[0]} {w[1]} [{j[2]}] {w[2]}" if len(w) == 3 else f"{c[0]} [{j[2]}]"
    land = float(next((s["t0"] for s in reversed(j[0]) if s.get("t1", 0) >= 1e3), tc + 2.0))    # where the blend is through
    return (name, pre + j[0], CN._route_of(j[2], "direct", tc, land), [0.0, tc], tc, key, "jump point")
