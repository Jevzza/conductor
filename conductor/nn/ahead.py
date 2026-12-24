"""2026-12-20 pass 24 (docs/goals.md "Change before the song does"): the moves that let the net leave a part before the
song's own next part, when that part won't fit. Off unless CONDUCTOR_AHEAD_MOVES=1 (then live too: the move list is the
game's; the switch goes in the net's switch file, nn/preflight.py).

The pass 23 exam: on 37 % of the moments where a calm stretch runs into the song's intense part, no winning move was on
offer. In a fight the in-song slots all point at fight landings (candidates' `hot_`), so there was no real loop, and the
in-song blends are 4-8 bars long: most land after the part they should beat. Two slots are added, always present (a
"stays" row when they don't apply), whenever the playing song turns from calm to intense or back within HOT_S s - what the
net can see live; the crowd when that part arrives is the teachers' business (feedback.FLAGS_A):
  loop   back to the start of the part playing (if it has played 8 s or more), beat-locked where it can be
  fit    another part of the kind playing now (an intense one in an intense part, a calm one in a calm part)
each through the shortest-enough join: of the joins that can be built here, the longest one that still lands before the
next part starts; none does: the shortest one.
2026-12-21 pass 25 (CONDUCTOR_SHORT_LOOPS=1, nn/loops.py): that was the wrong way round. The two slots become four, both
tags as a straight join and as a 1-2 bar blend, on offer only within loops.window() of the next part and leaving on the
last bar line that still lands before it (short_moves); every other in-song move that stays at the same intensity is
rebuilt as a 1-2 bar blend (shorten)."""
from __future__ import annotations

import os
import random
import zlib

ON = os.environ.get("CONDUCTOR_AHEAD_MOVES", "0") == "1"
TAGS = ("loop", "fit")
from . import loops as LP, heard as HD
N_MOVES = len(TAGS) * (2 if LP.ON else 1) if ON else 0
LABEL = "in-song 2-bar blend"                 # a fixed label per slot (the training code reads labels by slot)
MAX_BLEND_S = 19.9                            # the longest blend the player builds (candidates' limit)
MIN_LOOP_S = 8.0
UP_ROLES = ("skirmish", "horde", "peak")


def _stay(pre, cur, tag: str, why: str):
    from .conductor_net import DEC
    return (f"in-song ahead {tag} ({why}, stays)", pre + [dict(cur, t1=1e4)], {"kind": "keep", "steps": [], "layers": []},
            [0.0, DEC], DEC, None, LABEL)


def _bar_line(st, t: float) -> float:
    import numpy as np
    db = st["db"]
    if len(db):
        j = int(np.argmin(np.abs(db - t)))
        if abs(db[j] - t) <= 0.3:
            return float(db[j])
        nx = db[(db >= t - 0.12) & (db < t + 2.0)]
        if len(nx):
            return float(nx[0])
    return float(t)


def boundary(st, p: float, rate: float):
    """(clip seconds from the decision, role) of the playing song's next part of the other kind within HOT_S, or None."""
    from .feedback import HOT_S
    from . import gpu_routes as GR
    up_now = GR.role_at(st, p) in UP_ROLES
    for s0, _, role, _ in st["sec"]:
        if s0 <= p + 0.05 or role == "skip" or (role in UP_ROLES) == up_now:
            continue
        dt = (float(s0) - p) / rate
        return (dt, role) if dt <= HOT_S else None
    return None


def _joins(cur, key, t_in, tj, rng):
    """[(segments, landing clip time, style)] of the AI blends (gpu_routes.is_lead) that can be built to t_in. Only
    those: the live director plays an "[style]" name with a lead style as that same blend (net_director._cue, ai), but
    anything else under this slot's label as a quick 2-bar blend - so no DJ / mix / plain-fade joins here."""
    from . import gpu_routes as GR
    out, seen = [], set()
    tries = [("layer*", "lead"), ("layer*", "lead"), ("rhyfirst4", "lead"), ("basscarry4", "lead"), ("drumbridge4", "lead")]
    for style, entry in tries:
        j = GR.join(cur, key, key, t_in, tj, style, entry, rng)
        if j is None or not GR.is_lead(j[2]) or j[2] in seen or j[1] - tj > MAX_BLEND_S:
            continue
        seen.add(j[2])
        out.append((j, entry))
    return out


def _stay_as(pre, cur, name: str, label: str):
    from .conductor_net import DEC
    return (name, pre + [dict(cur, t1=1e4)], {"kind": "keep", "steps": [], "layers": []}, [0.0, DEC], DEC, None, label)


def _short_join(cur, key, t_in, tj, L, rng):
    """A 1- or 2-bar blend (L first, else the other length) from clip time tj to t_in, or None (the beats don't lock)."""
    from . import gpu_routes as GR
    from ..routes import short_sample
    for n in (L, 3 - L):
        j = GR.join(cur, key, key, t_in, tj, short_sample(rng, n), "lead", rng)
        if j is not None:
            return j
    return None


def fill_join(m, st, cur, t_in: float, tj: float, rng):
    """CONDUCTOR_FILL_JOIN: from an intense part to an intense one through one bar of drums (the song's own fill, else its own
    drums on their own) that lands on the first beat of the new part. None: not such a move, or it can't be built."""
    from . import gpu_routes as GR
    if not (LP.hot(GR.role_at(st, float(m["pdec"]))) and LP.hot(GR.role_at(st, t_in + 0.05))):
        return None
    j = GR.join(cur, m["key"], m["key"], t_in, tj, "fill1", "lead", rng)
    if j is None or HD.ON and not HD.is_clean(m, ("", [dict(s) for s in m["pre"]] + j[0], {}, [], j[1], m["key"], LABEL)):
        return None
    return j


def fills(m, cands: list) -> list:
    """The in-song riser build slots as that fill, where they go from an intense part to an intense one. The other in-song
    blends stay in the list: which one is right is the net's call."""
    from . import gpu_routes as GR
    from .conductor_net import _route_of
    st = GR.struct().get(m["key"])
    if st is None:
        return cands
    npre, out = len(m["pre"]), []
    for i, c in enumerate(cands):
        land = next((s for s in reversed(c[1][npre:]) if s.get("t1", 0) >= 1e3), None)
        if c[6] != "in-song riser build" or c[0].endswith("stays)") or c[5] != m["key"] or land is None or c[1][npre].get("t1", 1e4) >= 1e3:
            out.append(c)
            continue
        t_in = float(land["at"]) + (float(c[4]) - float(land["t0"])) * float(land.get("rate", 1.0))
        tj = float(c[1][npre]["t1"])
        rng = random.Random(zlib.crc32(f"{m.get('src', m['key'])}|{float(m['pdec']):.2f}|fill|{i}".encode()))
        j = fill_join(m, st, m["cur"], _bar_line(st, t_in), tj, rng)
        if j is None:
            out.append(c)
            continue
        tail = c[0].split("]", 1)[1] if "]" in c[0] else f" loop -> @{t_in:.0f}s {GR.role_at(st, t_in + 0.05)}"
        out.append((f"{c[6]} [{j[2]}]{tail}", [dict(s) for s in m["pre"]] + j[0], dict(_route_of(j[2], "lead", tj, j[1]), steps=[]),
                    [0.0, j[1]], j[1], m["key"], c[6]))
    return out


def _straight(m, st, t_in: float, why: str, fade: float = 0.3):
    """A straight join to t_in on the first bar line the player can make (no beat lock needed), or None. "(~" in its name:
    it stays straight (conductor_net.candidates_x does not send it through the blend builder)."""
    from .conductor_net import DEC
    pre, cur, p = [dict(s) for s in m["pre"]], m["cur"], float(m["pdec"])
    rate = float(cur.get("rate", 1.0) or 1.0)
    tc = next((t for t in (DEC + (float(d) - p) / rate for d in st["db"] if d > p) if t >= DEC + LP.STRAIGHT_LEAD_S), None)
    if tc is None:
        return None
    segs = [dict(cur, t1=tc, fade_out=fade), {"key": m["key"], "t0": tc, "t1": 1e4, "at": t_in, "fade_in": fade}]
    return (f"{STRAIGHT} {p + (tc - DEC) * rate:.0f}s -> {t_in:.0f}s (~{why})", pre + segs,
            {"kind": "cutmix", "steps": [1], "layers": [{"name": "blend", "t0": tc - 0.3, "t1": tc + 0.3}]}, [0.0, tc], tc, m["key"], STRAIGHT)


STRAIGHT = "jump point"                       # the straight join plays as the song's jump points do: a quick fade on the bar line


def _targets(m, st, p, b_role_hot, hub, bar, rng) -> dict:
    """{"loop": [song times], "fit": [song times]} on bar lines, best first. loop: the start of the part playing (played
    MIN_LOOP_S or more), else of the whole stretch at this intensity. fit: other parts that fit the same crowd, those
    with more of it left than the window first (or the loop is needed again at once), drawn at random among those."""
    from . import gpu_routes as GR, conductor_net as CN
    key, cp = m["key"], GR.part_at(st, p)
    up_now = not b_role_hot if not hub else False
    out = {"loop": [], "fit": []}
    if cp is not None and cp[2] != "skip":
        for s in (float(cp[0]), LP.run_start(st, p)):
            if s is not None and p - s >= MIN_LOOP_S and _bar_line(st, s) not in out["loop"]:
                out["loop"].append(_bar_line(st, s))
    far = lambda ps: [s for s in ps if (cp is None or abs(s - float(cp[0])) > 0.5) and abs(s - p) >= 6.0]
    if up_now and CN.boss_now(m) and GR.peaks(key):
        pool = far([a for a, _ in GR.peaks(key)])
    elif up_now:
        pool = far(GR.parts(key, True, True)) or far(GR.parts(key, True))
    else:
        pool = far(GR.parts(key, False))
    left = {s: LP.lasts(st, s + 0.05, hub) for s in pool}
    w = LP.window(bar)
    good = [s for s in pool if left[s] > 2 * w]
    rest = sorted([s for s in pool if s not in good], key=lambda s: -left[s])
    rng.shuffle(good)
    out["fit"] = [t for t in (_bar_line(st, s) for s in (good + rest)[:6]) if abs(t - p) >= 6.0]
    return out


def short_moves(m) -> list:
    """The four loop slots of CONDUCTOR_SHORT_LOOPS: (loop, fit) x (straight join, 1-2 bar blend). On offer while the
    song's next part of the other kind is less than loops.window() away; each leaves on the last bar line from which it
    still lands before that part. The crowd is not asked here: whether the loop is needed is the net's call."""
    import numpy as np
    from . import gpu_routes as GR
    from .conductor_net import DEC, _route_of
    from ..routes import short_sample
    pre, cur = [dict(s) for s in m["pre"]], m["cur"]
    kinds = ((STRAIGHT, "straight"), (LABEL, "blend"))
    none = lambda tag, lab, how, why: _stay_as(pre, cur, f"loop {tag} {how} ({why}, stays)", lab)
    every = lambda why: [none(t, lab, how, why) for t in TAGS for lab, how in kinds]
    st = GR.struct().get(m["key"])
    if st is None or len(st["db"]) < 4:
        return every("song unknown")
    p, rate, hub = float(m["pdec"]), float(cur.get("rate", 1.0) or 1.0), bool(m.get("hub"))
    now, bar = GR.role_at(st, p), LP.bar_of(st)
    if hub and now not in LP.CALM_ROLES:
        tg = [_bar_line(st, s) for s in GR.parts(m["key"], False) if abs(s - p) >= 6.0]   # out of the wrong part now: straight
        if not tg:                                        # joins need no beat lock (19 of 31 such moments had no way out before)
            return every("the hub: this part is not calm")
        tg.sort(key=lambda s: -LP.lasts(st, s + 0.05, True))
        out = []
        for i, tag in enumerate(TAGS):
            c = _straight(m, st, tg[i], "to a calm part, the hub") if i < len(tg) else None
            out += [c or none(tag, STRAIGHT, "straight", "no other calm part"), none(tag, LABEL, "blend", "the hub: straight or the in-song blends")]
        return out
    b = LP.next_other(st, p, LP.hot(now), hub)
    dt = None if b is None else (b[0] - p) / rate
    if dt is None or dt > LP.window(bar / rate):
        return every("no other kind of part near")
    tb = DEC + dt + LP.LAND_TOL
    lines = [DEC + (float(d) - p) / rate for d in np.asarray(st["db"], np.float64) if d > p]
    rng = random.Random(zlib.crc32(f"{m.get('src', m['key'])}|{p:.2f}|loops".encode()))
    tg = _targets(m, st, p, LP.hot(b[1]), hub, bar, rng)
    out = []
    for tag in TAGS:
        sw = [x for x in lines if x >= DEC + LP.STRAIGHT_LEAD_S and x <= tb]
        if not tg[tag]:
            out += [none(tag, lab, how, "no such part here") for lab, how in kinds]
            continue
        if not sw:
            out.append(none(tag, STRAIGHT, "straight", "no bar line left before the next part"))
        else:                                             # straight: on the last bar line, a very short fade
            tc, t_in, fade = sw[-1], tg[tag][0], 0.15 if tag == "loop" else 0.3
            segs = [dict(cur, t1=tc, fade_out=fade), {"key": m["key"], "t0": tc, "t1": 1e4, "at": t_in, "fade_in": fade}]
            out.append((f"{STRAIGHT} {p + (tc - DEC) * rate:.0f}s -> {t_in:.0f}s (~{tag} before the change)", pre + segs,
                        {"kind": "cutmix", "steps": [1], "layers": [{"name": "blend", "t0": tc - 0.3, "t1": tc + 0.3}]},
                        [0.0, tc], tc, m["key"], STRAIGHT))
        L, j = rng.choice((1, 2)), None
        if GR.FILL_JOIN:                                  # through one bar of drums, on the last bar line that lands in time
            for tj in [x for x in lines if x >= DEC + LP.LEAD_S and tb - LP.early(bar / rate) <= x + bar / rate <= tb][::-1]:
                j = next((q for q in (fill_join(m, st, cur, t, tj, rng) for t in tg[tag][:3]) if q is not None and q[1] <= tb + 1e-3), None)
                if j is not None:
                    break
            if j is not None:
                t_in = float(j[0][-1]["at"])
                role = GR.role_at(st, t_in + 0.05)
                out.append((f"in-song ahead [{j[2]}] {'loop' if tag == 'loop' else 'hot'} -> @{t_in:.0f}s {role}", pre + j[0],
                            dict(_route_of(j[2], "lead", tj, j[1]), steps=[]), [0.0, j[1]], j[1], m["key"], LABEL))
                continue
        if HD.ON:                                         # any length, as long as only this intensity is heard on the way
            got = _heard_loop(m, cur, pre, tg[tag], tag, lines, tb, rng)
            if got is not None:
                out.append(got)
                continue
        for t_in in tg[tag]:
            for n in (L, 3 - L):                          # the last bar line this length can leave on; a bar earlier if it must
                for tj in [x for x in lines if x >= DEC + LP.LEAD_S][::-1]:
                    if tj + n * bar / rate > tb or tj + n * bar / rate < tb - LP.early(bar / rate):
                        continue
                    j = GR.join(cur, m["key"], m["key"], t_in, tj, short_sample(rng, n), "lead", rng)
                    if j is not None and j[1] <= tb + 1e-3:
                        break
                    j = None
                if j is not None:
                    break
            if j is not None:
                break
        if j is None:
            out.append(none(tag, LABEL, "blend", "no short blend lands in time"))
            continue
        role = GR.role_at(st, t_in)
        out.append((f"in-song ahead [{j[2]}] {'loop' if tag == 'loop' else ('hot' if role in UP_ROLES else 'calm')} -> @{t_in:.0f}s {role}",
                    pre + j[0], dict(_route_of(j[2], "lead", tj, j[1]), steps=[]), [0.0, j[1]], j[1], m["key"], LABEL))
    return out


def _heard_loop(m, cur, pre, targets, tag, lines, tb, rng):
    """CONDUCTOR_HEARD: the loop slot's blend. It leaves on the last bar line before the song's own change (tb) from which
    nothing but the intensity playing is heard; its end may run past that change under the new part. 4-8 or 1-2 bars, onto the
    slot's own targets or a few bars inside a part like this one. None: nothing here keeps the intensity."""
    from . import gpu_routes as GR
    from .conductor_net import DEC, _route_of
    from ..routes import short_sample
    key, p, st = m["key"], float(m["pdec"]), GR.struct()[m["key"]]
    want = int(HD.kind_at(key, st, p + HD.STEP))
    near = targets[0] if targets else p
    inner = [t for t in HD.landings(key, want, near) if abs(t - p) >= 6.0]
    if tag == "fit":
        rng.shuffle(inner)
    leave = [x for x in lines if DEC + LP.LEAD_S <= x <= tb][::-1][:3]
    long_ = rng.random() < 0.5
    tries = 0
    for tj in leave:
        for t_in in (targets[:2] + inner[:3]):
            for style in (("layer*", None) if long_ else (None, "layer*")):
                tries += 1
                if tries > 16:
                    return None
                j = GR.join(cur, key, key, t_in, tj, style or short_sample(rng, rng.choice((1, 2))), "lead", rng)
                if j is None or not GR.is_lead(j[2]) or j[1] - tj > MAX_BLEND_S:
                    continue
                role = GR.role_at(st, t_in)
                c = (f"in-song ahead [{j[2]}] {'loop' if tag == 'loop' else ('hot' if role in UP_ROLES else 'calm')} -> @{t_in:.0f}s {role}",
                     pre + j[0], dict(_route_of(j[2], "lead", tj, j[1]), steps=[]), [0.0, j[1]], j[1], key, LABEL)
                w = HD.path(m, c)
                if w is not None and w[1] == w[2] and HD.seconds(w)[3] <= HD.TOL_S:
                    return c
    return None


_LEN = {"in-song AI blend": 2, "in-song DJ swap on the drop": 1, "in-song beat-mixed, basses swap": 1, "in-song 2-bar blend": 2,
        "in-song riser build": 2, "own build/bridge": 2}


def stays_same(m, st, t_land: float) -> bool:
    """This landing keeps the intensity playing (calm or intense). Off a peak onto a peak with a boss up is a change."""
    from . import gpu_routes as GR, conductor_net as CN
    p = float(m["pdec"])
    if LP.hot(GR.role_at(st, p)) != LP.hot(GR.role_at(st, t_land + 0.05)):
        return False
    return not (CN.boss_now(m) and GR.at_peak(m["key"], t_land + 0.05) and not GR.at_peak(m["key"], p))


def shorten(m, cands: list, skip=frozenset()) -> list:
    """CONDUCTOR_SHORT_LOOPS: every blend inside the song that stays at the same intensity, or goes up from a calm part to an
    intense one ("fast up, long down", 2026-12-21 user; the song's own builds and the riser build stay whole for a horde that
    is still coming), is a 1-2 bar one; where the beats can't lock, a straight join on the bar line. Changes down, song changes and the jump points (quick fades, 1 bar at most) are untouched."""
    from . import gpu_routes as GR
    from .conductor_net import _route_of
    st = GR.struct().get(m["key"])
    if st is None:
        return cands
    npre, out, had = len(m["pre"]), [], set()
    up_from = not LP.hot(GR.role_at(st, float(m["pdec"])))
    for i, c in enumerate(cands):
        if i in skip or c[6] not in _LEN or c[0].endswith("stays)") or c[5] != m["key"]:
            out.append(c)
            continue
        land = next((s for s in reversed(c[1][npre:]) if s.get("t1", 0) >= 1e3), None)
        a0 = c[1][npre]
        if land is None or a0.get("t1", 1e4) >= 1e3:
            out.append(c)
            continue
        t_in = float(land["at"]) + (float(c[4]) - float(land["t0"])) * float(land.get("rate", 1.0))
        up = up_from and LP.hot(GR.role_at(st, t_in + 0.05)) and c[6] not in ("in-song riser build", "own build/bridge")
        if not up and not stays_same(m, st, t_in):
            out.append(c)
            continue
        pre, cur, tj = [dict(s) for s in m["pre"]], m["cur"], float(a0["t1"])
        rng = random.Random(zlib.crc32(f"{m.get('src', m['key'])}|{float(m['pdec']):.2f}|short|{i}".encode()))
        j = _short_join(cur, m["key"], t_in, tj, _LEN[c[6]], rng)
        if j is not None and HD.ON and not up and not HD.is_clean(m, ("", pre + j[0], {}, [], j[1], m["key"], c[6])):
            j = None                                          # even 1-2 bars would play another intensity: straight
        if j is None:
            s = _straight(m, st, t_in, "up" if up else "same intensity") if round(t_in, 1) not in had else None
            had.add(round(t_in, 1))
            out.append(s or _stay_as(pre, cur, f"{c[6]} (no short blend here, stays)", c[6]))
            continue
        w, tail = c[0].split("[", 1)[0].rstrip() if "[" in c[0] else c[6], c[0].split("]", 1)[1] if "]" in c[0] else ""
        out.append((f"{w} [{j[2]}]{tail}", pre + j[0], dict(_route_of(j[2], "lead", tj, j[1]), steps=[]), [0.0, j[1]], j[1], m["key"], c[6]))
    return out


def moves(m, rng_unused=None) -> list:
    """The N_MOVES ahead slots for one moment (candidates' tuple layout)."""
    if LP.ON:
        return short_moves(m)
    from . import gpu_routes as GR
    from .conductor_net import DEC, BLEND_LEAD, _meta, _next_db, _route_of
    pre, cur = [dict(s) for s in m["pre"]], m["cur"]
    st = GR.struct().get(m["key"])
    if st is None:
        return [_stay(pre, cur, t, "song unknown") for t in TAGS]
    p, rate = float(m["pdec"]), float(cur.get("rate", 1.0) or 1.0)
    b = boundary(st, p, rate)
    if b is None:
        return [_stay(pre, cur, t, "no other kind of part ahead") for t in TAGS]
    rng = random.Random(zlib.crc32(f"{m.get('src', m['key'])}|{p:.2f}|ahead".encode()))   # its own dice: the other moves keep theirs
    tb = DEC + b[0]
    tj = DEC + _next_db(_meta().get(m["key"]), p, BLEND_LEAD)
    pA = p + (tj - DEC) * rate
    cp = GR.part_at(st, p)
    up_now = GR.role_at(st, p) in UP_ROLES
    tgt = {}
    if cp is not None and cp[2] != "skip" and p - float(cp[0]) >= MIN_LOOP_S:
        tgt["loop"] = _bar_line(st, float(cp[0]))
    # another part of the kind playing now, not this one, not one that starts just before the same line
    other = lambda ps: [s for s in ps if (cp is None or abs(s - float(cp[0])) > 0.5) and abs(s - p) >= 6.0]
    pool = (other(GR.parts(m["key"], True, True)) or other(GR.parts(m["key"], True))) if up_now else other(GR.parts(m["key"], False))
    draw = lambda: _bar_line(st, rng.choice(pool)) if pool else None
    t_fit = GR.locking(m["key"], pA, m["key"], draw, 6) if GR.SEAMLESS else draw()
    if t_fit is not None and abs(t_fit - p) >= 6.0:
        tgt["fit"] = t_fit
    out = []
    for tag in TAGS:
        t_in = tgt.get(tag)
        if t_in is None:
            out.append(_stay(pre, cur, tag, "no such part here"))
            continue
        js = _joins(cur, m["key"], t_in, tj, rng)
        if not js:
            out.append(_stay(pre, cur, tag, "no blend can be built"))
            continue
        ok = [x for x in js if x[0][1] < tb]
        (j, entry) = max(ok, key=lambda x: x[0][1]) if ok else min(js, key=lambda x: x[0][1])   # else the shortest
        role = GR.role_at(st, t_in)
        name = f"in-song ahead [{j[2]}] {'loop' if tag == 'loop' else ('hot' if role in UP_ROLES else 'calm')} -> @{t_in:.0f}s {role}"
        out.append((name, pre + j[0], dict(_route_of(j[2], "lead", tj, j[1]), steps=[]),
                    [0.0, j[1]], j[1], m["key"], LABEL))
    return out
