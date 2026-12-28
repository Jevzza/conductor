"""The live transition styles, rebuilt as GPU timelines for the Conductor net (2026-12-09, plan step M2).

User (first shadow replay): "there's absolutely zero transitions happening here. It's just cutting into a new song.
All that transition work we did, none of it's represented here." The net trained on six crude joins; the real
joins (routes._join: blends on the bar, echo out, Darktide's own rules, the DJ bass swap, DJ swap on the drop,
the layered AI blends with hooks, entering through a song's own build-up into its drop) only existed on the CPU.

Each style here is the same recipe as routes._join, written as segments for gpu_render: tempo-matched tails of
the old song, frequency splits as mel-band masks, echoes as delayed copies, layer plans (routes.layer_plan) as
per-stem gain lanes, hooks as extra melody segments. What is NOT modelled (kept small on purpose; `validate`
measures the gap per style against the real CPU render): rubberband pitch handling, the vocal guard, level
holding (_hold_level / _adapt_plan), sprinkled sounds.

    python -m conductor.nn.gpu_routes struct      build the song-structure table (roles, builds, hooks)
    python -m conductor.nn.gpu_routes validate    GPU vs CPU renders, per style -> cache/nn/gpu_routes_check.json
"""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np

from .seam import HERE

STRUCT = os.path.join(HERE, "cache", "nn", "song_struct.pkl")
RUNWAY_S = 75.0        # 2026-12-10: within this many s of the song end, loop-back jump points are offered first
RUNWAY_GAIN = 30.0     # a loop back must buy at least this much more song
SAME_E = 0.12          # 2026-12-10: "same part" = same role, energy within this (the loop reward uses it)
N_FREE = 2             # 2026-12-10 user: jumps the net finds itself - any downbeat to any downbeat; SeamNet scores
                       # them, so the net learns where a seamless jump exists instead of only using pre-analysed ones


def part_at(st: dict, t: float):
    """The song section (start, end, role, energy) playing at song time t, or None."""
    return next((x for x in st["sec"] if x[0] <= t + 0.05 < x[1]), None)


def same_part(a, b) -> bool:
    return a is not None and b is not None and a[2] == b[2] and abs(a[3] - b[3]) <= SAME_E
CHECK = os.path.join(HERE, "cache", "nn", "gpu_routes_check.json")
UP = {"explore": 0, "bridge": 0, "build": 1, "skirmish": 2, "horde": 3, "peak": 4}

# The song-change joins the net chooses between, named as the live log names them.
#   label: (style, entry)   entry "direct" = straight into the section on the bar; "lead" = through its build-up
JOIN_SET = {
    "1-bar blend": ("xfade1", "direct"),
    "2-bar blend": ("xfade2", "direct"),
    "echo out": ("echo", "direct"),
    "Darktide-style": ("game", "direct"),
    "punch in": ("punch", "direct"),
    "beat-mixed, basses swap": ("mix", "lead"),
    "DJ swap on the drop": ("dj*", "lead"),          # dj / djverb / djblend
    "AI blend": ("layer*", "lead"),                   # a layered recipe / generated plan, with hooks
}
# 2026-12-12 user: "in the join trainer it pulled hooks, risers and other shit and remixed them on the fly". The net
# never had the trainer's riser / fill lead-ins. Opt-in: a net trained without them keeps its own move list.
RISERS = os.environ.get("CONDUCTOR_RISERS", "0") == "1"
if RISERS:
    JOIN_SET["riser build"] = ("rise*", "lead")       # strip2 / strip4 (A thins out, B's riser) or fill1 (B's drum fill)
JOIN_LABELS = tuple(JOIN_SET)
# 2026-12-12 user: "it's not moving to the boss music or peak part of a song when the boss shows up". With this on,
# every move offered while a boss is up lands on a peak part, and the director makes one if the music isn't at one.
BOSS = os.environ.get("CONDUCTOR_BOSS", "0") == "1"


# 2026-12-23 user, on two quick jumps inside a song: "one bar where it just might be the drum ... hitting the toms, to bridge into a
# section really quickly". CONDUCTOR_FILL_JOIN=1 (live too: in the switch file): the loop slots and the in-song riser build are a
# one-bar drum fill when an intense part goes to an intense one (ahead.fill_join).
FILL_JOIN = os.environ.get("CONDUCTOR_FILL_JOIN", "0") == "1"
# 2026-12-23 user, on an intense song going to an intense song through one bar: "it'd be nice to have more of an introduction to the
# song so that you know it's coming" (and on the drop). CONDUCTOR_SONG_INTRO=1 (live too): no lead-in of under 4 bars to another song.
SONG_INTRO = os.environ.get("CONDUCTOR_SONG_INTRO", "0") == "1"


def is_lead(style: str) -> bool:
    """A layered blend (recipe or generated plan): L bars over the old music, whatever join it stands in for."""
    if FILL_JOIN and style == "fill1":                    # the player builds it as the lead-in it is, in any slot
        return True
    return style.startswith(("gen4_", "gen6_", "gen8_", "rhyfirst", "drumbridge", "basscarry", "gen1_", "gen2_"))   # gen1 / gen2: nn/loops.py


def handover(rng, L: int) -> str:
    """A long blend for beats that can't lock: the old beat leaves, the melodies cross over one bar, the new beat
    comes in. No two beats, no hooks or teasers over a beat they don't sit on - nothing in it can be off beat."""
    from .. import routes
    d = rng.choice((1, 2)) if L == 8 else 1                       # the old drums + bass fade out from this bar
    x = d + (rng.choice((1, 2)) if L == 8 else 1)                 # melodies cross here
    n = rng.choice((x + 1, L)) if L == 8 else L                   # the new beat
    s = routes.gen_name({"L": L, "a": [d, d, x], "b": [n, n, x], "fade": [1, 1, 1, 0, 0, 1], "hook": (0, 0), "loud": 0,
                         "trail": 0, "ramp": 0, "eq": routes.knob_sample(rng)})
    routes.register_gen(s)
    return s


def peaks(key: str) -> list:
    """The song's most intense parts [(start, end)]: its peak parts, else its horde parts, else its loudest one."""
    st = struct().get(key)
    if st is None:
        return []
    if "_peaks" not in st:
        real = [s for s in st["sec"] if s[2] != "skip" and s[1] - s[0] >= 6 and s[0] < st["len"] - 24]
        st["_peaks"] = next((v for v in ([s for s in real if s[2] == r] for r in ("peak", "horde")) if v),
                            [max(real, key=lambda s: s[3])] if real else [])
        st["_peaks"] = [(float(s[0]), float(s[1])) for s in st["_peaks"]]
    return st["_peaks"]


def at_peak(key: str, t: float) -> bool:
    return any(a - 0.3 <= t < b for a, b in peaks(key))


def boss_song(key: str) -> bool:
    """Music for a boss: the song has a real peak part."""
    st = struct().get(key)
    return bool(st) and any(s[2] == "peak" and s[1] - s[0] >= 6 and s[0] < st["len"] - 24 for s in st["sec"])


# 2026-12-12 user: "if we're playing a song that is entirely just calm ... it should be allowed to change if it doesn't have
# the music type that is required for the situation". 191 of 818 songs have no intense part, 93 no calm one.
FIT = os.environ.get("CONDUCTOR_FIT", "0") == "1"


# 2026-12-13 user, on a song whose strongest parts are skirmish ones: they "could be used for skirmishes, but absolutely
# should not be used for hordes or fights", and such a song may be left early. With this on, only horde / peak parts
# count as intense while a horde is on (conductor_net.horde_on).
BIG = os.environ.get("CONDUCTOR_BIG", "0") == "1"


# 2026-12-13 user: "no administration shackles": every kind of move is on offer whatever the game does, and the net has learned
# which ones are wrong (nn/feedback.py). BOSS / FIT / FIGHT / BIG are off then.
FREE = os.environ.get("CONDUCTOR_FREE", "0") == "1"


def parts(key: str, hot: bool, big: bool = False) -> list:
    """Starts of the song's intense (hot; big = horde / peak only) or calm parts; [] = it has none."""
    st = struct().get(key)
    if st is None:
        return []
    ok = (lambda r: UP.get(r, 0) >= (3 if big else 2)) if hot else (lambda r: r in ("explore", "bridge"))
    return [float(s[0]) for s in st["sec"] if ok(s[2]) and s[1] - s[0] >= 6 and s[0] < st["len"] - 24]


def fit_landing(key: str, rng, hot: bool):
    """A bar line at the start of one of those parts, or None."""
    ps = parts(key, hot)
    if not ps:
        return None
    s0, db = rng.choice(ps), struct()[key]["db"]
    if len(db):
        j = int(np.argmin(np.abs(db - s0)))
        if abs(db[j] - s0) <= 0.3:
            return float(db[j])
        db = db[(db >= s0 - 0.12) & (db < s0 + 2.0)]
    return float(db[0]) if len(db) else float(s0)


# 2026-12-12 user: "it loops into builds when you're in the middle of a skirmish or a fight, when it should be trying to
# move to the more intense part of the song ... it should be doing it during lulls, not during the height of a fight".
FIGHT = os.environ.get("CONDUCTOR_FIGHT", "0") == "1"


def hot_at(key: str, t: float, big: bool = False) -> bool:
    st = struct().get(key)
    return bool(st) and UP.get(role_at(st, t), 0) >= (3 if big else 2)


def fight_landing(key: str, rng, p: float | None = None, big: bool = False):
    """A bar line at the start of an intense part, the song's biggest ones first (not the one at p); None = it has none."""
    st, ps = struct().get(key), parts(key, True, big)
    if p is not None:
        ps = [s for s in ps if abs(s - p) >= 6.0]
    big = [s for s in ps if UP.get(role_at(st, s + 0.05), 0) >= 3]
    if not ps:
        return None
    s0, db = rng.choice(big if big and rng.random() < 0.75 else ps), st["db"]
    if len(db):
        j = int(np.argmin(np.abs(db - s0)))
        if abs(db[j] - s0) <= 0.3:
            return float(db[j])
        db = db[(db >= s0 - 0.12) & (db < s0 + 2.0)]
    return float(db[0]) if len(db) else float(s0)


def peak_landing(key: str, rng, p: float | None = None):
    """A bar line at the start of one of the song's peak parts (not the one playing at p)."""
    st, ps = struct().get(key), peaks(key)
    if p is not None:
        ps = [x for x in ps if abs(x[0] - p) >= 6.0] or ps
    if not ps:
        return None
    s0 = rng.choice(ps)[0]
    db = st["db"]
    if len(db):
        j = int(np.argmin(np.abs(db - s0)))                      # its bar line (sections and bars come from two trackers)
        if abs(db[j] - s0) <= 0.3:
            return float(db[j])
    db = db[(db >= s0 - 0.12) & (db < s0 + 2.0)]
    return float(db[0]) if len(db) else float(s0)
# 2026-12-12 user on pass 10b: "in its haste to get back to the action ... very sudden"; "it shouldn't be using a random
# target for free jumps, it should be very much calculated to be seamless. If that's hard it needs the AI blends, which
# take longer and that's ok". With this on: no free jumps, only jump points whose measured seam (rhythm + harmony,
# jumps.seam_score) is >= SEAM_MIN; every other in-song move is an AI blend, 8 bars where the song allows it.
SEAMLESS = os.environ.get("CONDUCTOR_SEAMLESS", "0") == "1"
SEAM_MIN = 0.9
END_S = 18.0 if SEAMLESS else 6.0                     # the song runs out this soon: leave now (an 8-bar blend needs ~14 s)
LAYERED = ("rhyfirst4", "rhyfirst8", "drumbridge4", "drumbridge8", "basscarry4", "basscarry8",   # the live director's
           "gen4_113442111001h31t0", "gen8_734654021211h321t1", "gen8_472730210011h221t0",      # recipes + AI blends
           "gen8_438432112101h411t1", "gen4_414021102010h21t0")                                # it played in game
_S: dict = {}


# ── song structure (CPU once, cached; the GPU loop only reads it) ───────────────
def struct() -> dict:
    """{key: {"sec": [(start, end, role, energy)], "db": downbeats, "beats": beats, "len", "hooks": [(t, len)],
    "build_into": {section start: build start (2 bars before)}}} for every song the GPU renderer knows."""
    global _S
    if _S:
        return _S
    if os.path.exists(STRUCT):
        _S = pickle.load(open(STRUCT, "rb"))
        return _S
    from . import conductor_net as CN, song_prep                 # nothing made yet: every known song of every playlist
    _S = song_prep.merge(STRUCT, song_prep.all_structs(CN._meta()))
    return _S


def song_struct(tr) -> dict:
    """One library song's entry of struct() (song processing: nn/song_prep.py)."""
    from ..song_roles import role_of
    from .. import hooks
    from .. import routes
    secs = [(float(s.start), float(s.end), role_of(s) or "skip", float(s.energy)) for s in tr.segments]
    bi = {}
    for s in tr.segments:
        b = routes._builds_into(tr, s)
        if b is not None:
            bi[round(float(s.start), 2)] = float(b)
    hk = []
    try:
        pk = hooks.picked(tr)
        if isinstance(pk, dict):
            hk = [pk]
        elif isinstance(pk, list):
            hk = [h for h in pk if h.get("kind") != "sound"]
        elif pk != "none":
            p = os.path.join(hooks.CACHE, hooks._key(tr) + ".json")
            hk = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else []
    except Exception:
        hk = []
    # 2026-12-09 user: "jumping to non-blended parts ... completely different tone and no lead in or outs".
    # In-song moves use the live director's jump points only (director._jump_point): bars that sound
    # alike, score >= 0.7, on phrase lines, landing in a section that sounds like where it leaves.
    jp = []
    phrased = bool(tr.phrases)
    for frm, to, sc in (tr.jumps or []):
        if sc < 0.7:
            continue
        if phrased and not (tr.on_phrase(frm) and tr.on_phrase(to, tol=0.2)):
            continue
        a_, d_ = tr.segment_at(frm), tr.segment_at(to)
        if d_ is None or to > d_.end - 8.0:
            continue
        if a_ is not None and d_ is not a_ and a_.timbre is not None and d_.timbre is not None                         and float(a_.timbre @ d_.timbre) < 0.3:
            continue
        bars_ = tr.downbeats or []                        # leave on the song's bar line: both ends move alike
        near_ = min(bars_, key=lambda x: abs(x - frm)) if bars_ else frm
        dt_ = near_ - frm if abs(near_ - frm) <= 0.12 else 0.0
        jp.append((float(frm + dt_), float(to + dt_), float(sc)))
    # entries (director._entry_start): a song comes in through a build-up / bridge leading to a part
    ent = []
    segs = tr.segments
    for i, s_ in enumerate(segs[:-1]):
        nx = segs[i + 1]
        leads = s_.bridge or s_.label == "build" or getattr(s_, "user_role", None) in ("build", "bridge")
        if leads and s_.length >= 6 and not s_.skip:
            ent.append((float(s_.start), float(nx.start), float(nx.energy), role_of(nx) or "skip"))
    return {"jumps": jp, "entries": ent,
            "open": (float(segs[0].start), float(segs[0].energy), bool(segs[0].skip)) if segs else None,
            "sec": secs, "db": np.array(tr.downbeats or tr.beats[::4], np.float32),
            "beats": np.array(tr.beats, np.float32), "len": float(tr.duration),
            "mean_e": float(tr.mean_energy), "title": tr.title,
            "hooks": [(float(h["t"]), float(h.get("len") or 4.0)) for h in hk], "build_into": bi,
            "en": np.asarray(tr.energy, np.float32)}              # per second: nn/heard.py tells calm lead-ins from intense ones


def _beat(st, t: float) -> float:
    b = st["beats"]
    j = int(np.searchsorted(b, t))
    j = min(max(j, 1), len(b) - 1) if len(b) > 1 else 0
    return float(b[j] - b[j - 1]) if len(b) > 1 and b[j] > b[j - 1] else 0.5


def _bars_len(st, t: float, bars: int) -> float:
    db = st["db"][st["db"] > t + 0.1]
    return float(db[bars - 1] - t) if len(db) >= bars else bars * 4 * _beat(st, t)


def _speed(sa, ta, sb, tb, same: bool) -> float:
    """routes._speed: the old song nudged onto the new one's beat (half/double counts), only small nudges."""
    if same:
        return 1.0
    r = np.log2(_beat(sa, ta) / _beat(sb, tb))
    r -= np.round(r)
    return float(2 ** r) if abs(r) < 0.085 else 1.0


def role_at(st, t: float) -> str:
    for s0, s1, r, _ in st["sec"]:
        if s0 <= t + 0.05 < s1:
            return r
    return "explore"


def lead_start(st, t_land: float, L: int):
    db = st["db"][st["db"] < t_land - 0.1]
    return float(db[-L]) if len(db) >= L and db[-L] >= 0 else None


def hook_near(st, t: float):
    hs = st["hooks"]
    return min(hs, key=lambda h: abs(h[0] - t)) if hs else None


_CO: dict = {}


def callout(key: str, kind: str, max_s: float):
    """routes._callout as a song position: (song time, length, stem) of the song's best riser / fill, or None."""
    if key not in _CO:
        try:
            p = os.path.join(HERE, "cache", "stems", key + "_callouts.json")
            _CO[key] = sorted(json.load(open(p, encoding="utf-8"))["callouts"], key=lambda c: -c.get("score", 0))
        except (OSError, ValueError, KeyError):
            _CO[key] = []
    c = next((c for c in _CO[key] if c["type"] == kind and c["len"] <= max_s + 0.05), None)
    return None if c is None else (float(c["t"]), float(c["len"]), c.get("source") if c.get("source") in ("drums", "bass") else "top")


def _lanes(plan, x0: float, m: float, tail: bool):
    """Layer plan lanes (fractions of the blend) -> {stem: [(clip t, gain)]} for one side."""
    g = {}
    for lane, stem in (("drums", "drums"), ("bass", "bass"), ("melody", "top")):
        p = next((q["pts"] for q in plan if q["lane"].endswith(" " + lane)), None)
        if p is None:
            continue
        pts = [(x0 + float(x) * m, float(v)) for x, v in p]
        g[stem] = [(-1e5, pts[0][1])] + pts + [(1e5, pts[-1][1] if tail else 0.0)]
    for lane, knob in (("low", "eqlo"), ("high", "eqhi")):       # routes.EQS (CONDUCTOR_BLEND_CTL); full again after the landing
        p = next((q["pts"] for q in plan if q["lane"].endswith(" " + lane)), None)
        if p is not None:
            pts = [(x0 + float(x) * m, float(v)) for x, v in p]
            g[knob] = [(-1e5, 1.0), (x0 - 1e-3, 1.0)] + pts + [(1e5, 1.0 if tail else pts[-1][1])]
    return g


# ── one join, as GPU segments ───────────────────────────────────────────────────
def _lock(ka, ta, kb, tb, dur) -> bool:
    from . import beatlock
    return beatlock.lock(ka, float(ta), kb, float(tb), float(dur))


def locks8(ka: str, ta: float, kb: str, t: float) -> bool:
    b0 = lead_start(struct()[kb], t, 8) if kb in struct() else None
    return b0 is not None and _lock(ka, ta, kb, b0, t - b0)


def locking(ka: str, ta: float, kb: str, draw, tries: int = 10):
    """A landing from draw() whose 8-bar run-in locks to ka's beat from ta; the first one drawn when none does."""
    first, seen = None, set()
    for _ in range(tries):
        t = draw()
        if t is None or t in seen:
            continue
        seen.add(t)
        first = t if first is None else first
        if locks8(ka, ta, kb, t):
            return t
    return first


def join(cur: dict, ka: str, kb: str, t_in: float, tj: float, style: str, entry: str, rng):
    """Segments that replace everything from clip time tj on, for a change from the playing segment `cur`
    (song ka) to song kb at t_in (its landing section start). Returns (segments, landing clip time, style used)
    or None when the style can't be built here. tj sits on A's bar line (the switch)."""
    S = struct()
    sa, sb = S.get(ka), S.get(kb)
    if sa is None or sb is None:
        return None
    rate_a = cur.get("rate", 1.0)
    pA = lambda t: cur["at"] + (t - cur["t0"]) * rate_a          # A's song time at clip time t
    same = ka == kb
    out = [dict(cur, t1=tj, fade_out=0.0)]                       # A as it was, up to the switch
    full = lambda t0, at, **kw: dict({"key": kb, "t0": t0, "t1": 1e4, "at": at}, **kw)
    if style == "dj*":
        style = rng.choice(("dj", "dj", "djverb", "djblend"))
    if style == "rise*":                                          # what this song can do: its riser, else its drum fill
        beat_ = _beat(sb, t_in)
        opts = [s for s in ("strip4", "strip2") if callout(kb, "riser", 4 * int(s[-1]) * beat_)]
        opts += ["fill1"] if callout(kb, "fill", 4 * beat_) else []
        if SONG_INTRO and not same:
            opts = ["strip4"]
        style = rng.choice(opts or ["strip4"])                    # neither: strip4 rises on the song's own lead-up
    if style == "layer*":                                         # as the live director: its recipes or a generated plan
        if rng.random() < 0.4:
            style = rng.choices(("basscarry", "rhyfirst", "drumbridge"), (0.37, 0.35, 0.28))[0] + rng.choice(("4", "8"))
        else:
            from ..routes import gen_sample
            style = gen_sample(rng, True, rng.choice((4, 8)))
        if SEAMLESS:                                             # take the time: 8 bars, 4 only where 8 don't fit
            style = style.replace("4", "8", 1) if style[-1] == "4" and not style.startswith("gen") else style
            if style.startswith("gen4"):
                from ..routes import gen_sample
                style = gen_sample(rng, True, 8)
            if lead_start(sb, t_in, 8) is None:
                style = "rhyfirst4"

    if entry == "lead" and style in ("mix", "dj", "djverb", "djblend"):
        b0 = sb["build_into"].get(round(t_in, 2))
        if b0 is None:                                           # no build: lead in over its last 4 bars instead
            b0 = lead_start(sb, t_in, 4)
        elif len(sb["db"]):                                      # 2026-12-11 (G5): a build start is a section line,
            db_ = sb["db"][sb["db"] < t_in - 0.9]                # not always a bar line - off-grid it put the whole
            if len(db_):                                         # lead-in (and the landing) ~120 ms off A's beat
                b0 = float(db_[np.argmin(np.abs(db_ - b0))])
        if SEAMLESS and b0 is not None and t_in - b0 < 3.8 * 4 * _beat(sb, b0):
            b0 = lead_start(sb, t_in, 4)                         # a short build: start earlier, 4 bars at least
        if b0 is None or t_in - b0 < 1.0:
            return None
        if SEAMLESS and not _lock(ka, pA(tj), kb, b0, t_in - b0):  # both beats play at once here: only when they lock
            return None
        m = t_in - b0                                            # the build's length (step "until" - t_in)
        sp = _speed(sa, pA(tj), sb, b0, same)
        land = tj + m
        if style == "mix":                                       # A's lows stay, its top fades; B's top rises; basses swap on the drop
            out += [{"key": ka, "t0": tj, "t1": land, "at": pA(tj), "rate": sp, "band": (0, 200), "fade_out": 0.02},
                    {"key": ka, "t0": tj, "t1": tj, "at": pA(tj), "rate": sp, "band": (200, 0), "fade_out": m, "eqp": 1},
                    {"key": kb, "t0": land, "t1": land, "at": t_in, "band": (200, 0), "fade_in": m, "eqp": 1},
                    full(land, t_in)]
        else:                                                    # DJ swap: A full till B's drop, B's build rises under it, bass cut
            x = np.linspace(0, 1, 9)
            ga = [(-1e5, 1.0)] + [(tj + m * v, float(1 - 0.12 * v ** 3)) for v in x] + [(1e5, 1.0)]
            gb = [(-1e5, 0.0)] + [(tj + m * v, float(0.85 * v ** 1.5)) for v in x] + [(1e5, 0.85)]
            out += [{"key": ka, "t0": tj, "t1": land, "at": pA(tj), "rate": sp, "fade_out": 0.02,
                     "gains": {k: ga for k in ("drums", "bass", "top")}},
                    {"key": kb, "t0": tj, "t1": land, "at": b0, "band": (220, 0),
                     "gains": {k: gb for k in ("drums", "bass", "top")}},
                    full(land, t_in)]
            if style == "djblend":                               # A's top carries on 1-2 bars past the drop, fading
                oh = (1 if rng.random() < 0.5 else 2) * 4 * _beat(sa, pA(tj) + m * sp) / sp
                out.append({"key": ka, "t0": land, "t1": land, "at": pA(tj) + m * sp, "rate": sp, "band": (250, 0),
                            "fade_out": oh, "eqp": 1})
            elif style == "djverb":                              # A's next quarter-second washes out in a ~2 s tail
                a1 = pA(tj) + m * sp
                for r in range(8):
                    out.append({"key": ka, "t0": land + r * 0.25, "t1": land + (r + 1) * 0.25, "at": a1,
                                "band": (300, 7000), "gains": {k: [(-1e5, 0.4 * 0.62 ** r), (1e5, 0.4 * 0.62 ** r)]
                                                                for k in ("drums", "bass", "top")}})
        return out, land, style

    if entry == "lead" and style in ("strip2", "strip4", "fill1"):   # routes._join: strip* / fill1
        L = int(style[-1])
        b0 = lead_start(sb, t_in, L)
        if b0 is None:
            return None
        m = _bars_len(sb, b0, L)
        own_fill = FILL_JOIN and same and style == "fill1" and callout(kb, "fill", m) is not None
        if SEAMLESS and not own_fill and (style == "fill1" or callout(kb, "riser", m) is None) and not _lock(ka, pA(tj), kb, b0, m):
            return None                                          # its own beat would play over one it doesn't sit on (a fill alone: no)
        land = tj + m
        sp = _speed(sa, pA(tj), sb, b0, same)
        xs_ = np.linspace(0, 1, 9)
        lane = lambda f, stems=("drums", "bass", "top"): {
            k: ([(-1e5, f(0.0))] + [(tj + m * float(v), float(f(v))) for v in xs_] + [(1e5, f(1.0))]) if k in stems
            else [(-1e5, 0.0), (1e5, 0.0)] for k in ("drums", "bass", "top")}
        strip = style.startswith("strip")
        hi = (lambda v: 1 - 0.4 * v) if strip else (lambda v: 0.85)
        lo = (lambda v: (1 - v) ** 2) if strip else (lambda v: 1 - v)
        a = {"key": ka, "t0": tj, "t1": land, "at": pA(tj), "rate": sp, "fade_out": 0.02}
        out += [dict(a, band=(220, 0), gains=lane(hi)), dict(a, band=(0, 220), gains=lane(lo))]
        co = callout(kb, "riser" if strip else "fill", m)
        if co is not None:                                       # it ends exactly on the landing
            k0 = land - co[1]
            g = (lambda v: 0.9 * (0.3 + 0.7 * min(1.0, max(0.0, (v * m - (k0 - tj)) / co[1])))) if strip else (lambda v: 0.9)
            out.append({"key": kb, "t0": k0, "t1": land, "at": co[0], "gains": lane(g, (co[2],))})
        elif strip:                                              # no riser: B's own lead-up, filtered
            out.append({"key": kb, "t0": tj, "t1": land, "at": b0, "band": (300, 0), "gains": lane(lambda v: 0.6 * v * v)})
        else:
            out.append({"key": kb, "t0": tj, "t1": land, "at": b0, "gains": lane(lambda v: 0.9, ("drums",))})
        out.append(full(land, t_in))
        return out, land, style

    if entry == "lead":                                          # layered blends: L bars of B laid over A, landing on t_in
        from .. import routes
        routes.register_gen(style)
        L = routes.LEAD_STYLES.get(style, 4)
        if L in (6, 8) and 4 * L * _beat(sb, t_in) > 16.0:      # slow song: 8 bars would land past what the net hears
            s4 = style.replace(str(L), "4", 1)
            routes.register_gen(s4)
            style, L = (s4, 4) if s4 in routes.LEAD_STYLES else ("rhyfirst4", 4)
        b0 = lead_start(sb, t_in, L)
        if b0 is None:
            return None
        m = _bars_len(sb, b0, L)
        if (SEAMLESS or L < 4) and not _lock(ka, pA(tj), kb, b0, m):       # 2026-12-12 user: "AI blends completely off beat"
            if L < 4:                                            # 1-2 bars: no room to hand over, so not on offer
                return None
            from . import heard as HD_
            style = (HD_.beat_swap(rng, sa, pA(tj), _speed(sa, pA(tj), sb, b0, same), sb, b0, L) if HD_.ON else None) or handover(rng, L)
        land = tj + m
        drop = UP.get(role_at(sb, t_in), 2) >= 2 and role_at(sb, t_in - 1.0) in ("build", "bridge")
        plan = routes.layer_plan(style, drop)
        if not plan:
            return None
        sp = _speed(sa, pA(tj), sb, b0, same)
        out += [{"key": ka, "t0": tj, "t1": land, "at": pA(tj), "rate": sp, "gains": _lanes(
                    [q for q in plan if q["lane"].startswith("A ")], tj, m, False)},
                {"key": kb, "t0": tj, "t1": 1e4, "at": b0, "hold": (tj, land), "gains": _lanes(
                    [q for q in plan if q["lane"].startswith("B ")], tj, m, True)}]
        for side, key, st_, t_ref in (("B", kb, sb, t_in), ("A", ka, sa, pA(tj))):
            ln = next((q["pts"] for q in plan if q["lane"] == f"{side} hook"), None)
            hk = hook_near(st_, t_ref)
            if ln is None or hk is None:
                continue
            x_on = next((x for x, v in ln if v > 0), None)
            if x_on is None:
                continue
            h0 = tj + float(x_on) * m                            # the hook plays from ITS start where its lane opens
            pts = [(tj + float(x) * m, float(v)) for x, v in ln]
            out.append({"key": key, "t0": h0, "t1": min(land, h0 + hk[1]), "at": hk[0], "band": (250, 0),
                        "gains": {"drums": [(-1e5, 0.0), (1e5, 0.0)], "bass": [(-1e5, 0.0), (1e5, 0.0)],
                                  "top": [(-1e5, 0.0)] + pts + [(1e5, 0.0)]}})
        return out, land, style

    # direct: B's section starts on the switch
    if SEAMLESS and style.startswith("xfade") and not _lock(ka, pA(tj), kb, t_in, 4 * int(style[-1]) * _beat(sb, t_in)):
        return None
    sp = _speed(sa, pA(tj), sb, t_in, same)
    beat = _beat(sa, pA(tj))
    bar = 4 * beat
    if style == "punch":
        out += [{"key": ka, "t0": tj, "t1": tj, "at": pA(tj), "fade_out": beat, "eqp": 1}, full(tj, t_in)]
    elif style in ("xfade1", "xfade2", "xfade4"):
        m = bar * int(style[-1])
        out += [{"key": ka, "t0": tj, "t1": tj, "at": pA(tj), "rate": sp, "fade_out": m, "eqp": 1},
                full(tj + m, t_in + m, fade_in=m, eqp=1)]
    elif style == "echo":
        d = beat / 2
        for r in range(1, 7):
            g = 0.55 ** r
            out.append({"key": ka, "t0": tj + (r - 1) * d, "t1": tj + r * d, "at": pA(tj) - d,
                        "gains": {k: [(-1e5, g), (1e5, g)] for k in ("drums", "bass", "top")}})
        out.append(full(tj, t_in))
    elif style == "game":                                        # Darktide's rules: up rings 1 s, down fades 5 s, level 2.5/2.5
        ru = UP.get(role_at(sb, t_in), 2) - UP.get(role_at(sa, pA(tj) - 0.1), 2)
        fo, fi = (1.0, 0.0) if ru > 0 else (5.0, 0.0) if ru < 0 else (2.5, 2.5)
        if SEAMLESS and fo > 1.0 and not _lock(ka, pA(tj), kb, t_in, fo):
            return None                                          # seconds of two beats that don't sit together
        out.append({"key": ka, "t0": tj, "t1": tj, "at": pA(tj), "fade_out": fo})
        out.append(full(tj + fi, t_in + fi, fade_in=fi) if fi else full(tj, t_in))
    elif style == "cut":
        out.append(full(tj, t_in))
    else:
        return None
    return out, tj, style


def entry(kb: str, t_land: float) -> float:
    """director._entry_start: where a direct join comes in so the new song arrives through its own build-up or
    bridge leading to (a part like) t_land - never straight into its most intense part."""
    st = struct().get(kb)
    if st is None:
        return t_land
    e_land = next((s[3] for s in st["sec"] if s[0] <= t_land + 0.05 < s[1]), 0.5)
    cands = [(abs(e - e_land), a) for a, nxt, e, r in st.get("entries", []) if r != "skip"]
    if cands:
        return min(cands)[1]
    op = st.get("open")
    if op and e_land >= 0.7 and op[1] < e_land - 0.15 and not op[2]:
        return op[0]                                              # at least come in from the song's opening
    return t_land


def in_song(cur: dict, key: str, p: float, tj: float, n_jump: int, n_lead: int, rng, boss: bool = False, fight: bool = False,
            big: bool = False):
    """In-song moves at song position p (clip time DEC): the song's jump points leaving within 8 s (director:
    jump_wait), seamed like the director (score >= 0.85: 0.15 s, else 0.3 s, linear) - and moves into the song's
    own build-up / breakdown with a 2-bar blend. Always n_jump + n_lead items (repeats pad; none = stay)."""
    from .conductor_net import DEC
    st = struct().get(key)
    rate = cur.get("rate", 1.0)
    jumps, leads = [], []
    if st is not None:
        js = [(frm, to, sc) for frm, to, sc in st.get("jumps", []) if 0.6 <= frm - p <= 8.0
              and (not SEAMLESS or sc >= SEAM_MIN) and (not boss or at_peak(key, to + 0.05))
              and (not fight or hot_at(key, to + 0.05, big))]
        js.sort(key=lambda j: -(j[2] - 0.04 * (j[0] - p)))
        if st.get("len", 1e9) - p < RUNWAY_S:                     # 2026-12-10: song running out - offer the loops
            js.sort(key=lambda j: j[1] > j[0] - RUNWAY_GAIN)       # back (to >= 30 s earlier) first; stable sort
        seen = set()
        for frm, to, sc in js:                                     # the best one per landing section
            sec = next((s[0] for s in st["sec"] if s[0] <= to + 0.05 < s[1]), to)
            if sec in seen:
                continue
            seen.add(sec)
            tc = DEC + (frm - p) / rate
            fade = 0.15 if sc >= 0.85 else 0.3
            segs = [dict(cur, t1=tc, fade_out=fade), {"key": key, "t0": tc, "t1": 1e4, "at": to, "fade_in": fade}]
            jumps.append((f"jump point {frm:.0f}s -> {to:.0f}s (~{sc:.2f})", segs, tc, "jump point"))
            if len(jumps) >= n_jump - (0 if SEAMLESS else N_FREE):
                break
        db = np.asarray(st.get("db", []), np.float32)
        dep = db[(db - p >= 0.6) & (db - p <= 8.0)]
        dst = db[(db > 4.0) & (db < st.get("len", 0) - 10.0)]
        tries = 0
        while not SEAMLESS and len(dep) and len(dst) and len(jumps) < n_jump and tries < 20:   # free jumps fill the empty slots
            tries += 1
            frm = float(dep[rng.randrange(len(dep))])
            near = [t for t in dst.tolist() if abs(t - frm) >= 4.0]
            if not near:
                break
            same = [t for t in near if same_part(part_at(st, frm - 0.1), part_at(st, t))]
            to = rng.choice(same if same and rng.random() < 0.5 else near)
            tc = DEC + (frm - p) / rate
            segs = [dict(cur, t1=tc, fade_out=0.3), {"key": key, "t0": tc, "t1": 1e4, "at": to, "fade_in": 0.3}]
            jumps.append((f"free jump {frm:.0f}s -> {to:.0f}s (~free)", segs, tc, "jump point"))
        for a, nxt, e, r in sorted(st.get("entries", []), key=lambda x: rng.random()):
            if a - 8.0 <= p <= nxt + 8.0:
                continue                                           # not the build we're in / just came through
            if boss and not at_peak(key, nxt + 0.05):
                continue
            if fight and not hot_at(key, nxt + 0.05, big):
                continue
            to_ = nxt if boss or fight else a                      # a boss: land ON the peak, its build plays in the blend
            j = join(cur, key, key, to_, tj, *(("layer*", "lead") if SEAMLESS else ("xfade2", "direct")), rng)
            if j is None or SEAMLESS and j[1] - tj > 19.9:
                continue
            leads.append((f"into its own {'build-up' if r in ('peak', 'horde', 'skirmish') else 'bridge'}"
                          f"{' [' + j[2] + ']' if SEAMLESS else ''} @{to_:.0f}s -> {r}",
                          j[0], j[1] if SEAMLESS else tj, "own build/bridge"))
            if len(leads) >= n_lead:
                break
    stay = lambda lab: (f"{lab} (none here: stays)", [dict(cur, t1=1e4)], DEC, lab)
    jumps = jumps + [jumps[i % len(jumps)] for i in range(n_jump - len(jumps))] if jumps else [stay("jump point")] * n_jump
    leads = leads + [leads[i % len(leads)] for i in range(n_lead - len(leads))] if leads else [stay("own build/bridge")] * n_lead
    return jumps + leads


USE_EVENTS = os.environ.get("CONDUCTOR_EVENTS", "0") == "1"
_EV: dict | None = None


def forget() -> None:
    """Songs were processed since: struct(), events() and the net's event inputs are read from disk again."""
    global _S, _EV
    _S, _EV = {}, None
    ef = sys.modules.get(__package__ + ".event_feats")
    if ef is not None:
        ef._BANK = ef._ST = None


def events() -> dict:
    """2026-12-11: landing spots from the song event map (song_events.pkl): real drops, hook A, peaks, calm parts
    (breakdown / chill), bridges - all on the song's own downbeats."""
    global _EV
    if _EV is None:
        import pickle
        _EV = {}
        p = os.path.join(HERE, "cache", "nn", "song_events.pkl")
        if os.path.exists(p):
            for k, r in pickle.load(open(p, "rb")).items():
                secs = r["sections"]
                _EV[k] = {"drop": [e[0] for e in r["events"] if e[1] == "drop"],
                          "hook": [h[0] for h in r.get("hooks", []) if h[2] == "A"],
                          "peak": [x[0] for x in secs if x[2] == "peak"],
                          "calm": [x[0] for x in secs if x[2] in ("breakdown", "chill")],
                          "bridge": [x[0] for x in r.get("spans", []) if x[2] == "bridge"],
                          "any": [x[0] for x in secs if x[2] not in ("intro", "outro")]}
                db = struct().get(k, {}).get("db", [])            # the map was made on the older bar lines: onto the song's own
                if len(db) > 1:
                    _EV[k] = {n: [float(db[int(np.argmin(np.abs(db - t)))]) for t in v] for n, v in _EV[k].items()}
    return _EV


def landing(kb: str, rng, up: bool | None = None) -> float | None:
    """A section of kb to land on: a drop (a section the song builds into) most of the time, else any real part."""
    st = struct().get(kb)
    if st is None:
        return None
    if USE_EVENTS and kb in events():                 # 2026-12-11: land on what the song itself marks
        E = events()[kb]
        mix = {True: (("drop", .5), ("hook", .3), ("peak", .2)), False: (("calm", .7), ("bridge", .3)),
               None: (("any", .6), ("hook", .2), ("drop", .2))}[up]
        opts = [(nm, w, [t for t in E[nm] if 4.0 <= t < st["len"] - 24]) for nm, w in mix]
        opts = [o for o in opts if o[2]]
        if opts:
            r_, acc = rng.random() * sum(o[1] for o in opts), 0.0
            for nm, w, ts in opts:
                acc += w
                if r_ <= acc:
                    return float(rng.choice(ts))
            return float(rng.choice(opts[-1][2]))
    ok = [s for s in st["sec"] if s[2] not in ("skip",) and s[1] - s[0] >= 6 and s[0] < st["len"] - 24]
    if up is not None:
        ok = [s for s in ok if (UP.get(s[2], 0) >= 2) == up] or ok
    built = [s for s in ok if round(s[0], 2) in st["build_into"]]
    pool = built if built and rng.random() < 0.7 else ok
    if not pool:
        return None
    s0 = rng.choice(pool)[0]
    db = st["db"]
    if len(db):
        j = int(np.argmin(np.abs(db - s0)))                      # its bar line (sections and bars come from two trackers)
        if abs(db[j] - s0) <= 0.3:
            return float(db[j])
    db = db[(db >= s0 - 0.12) & (db < s0 + 2.0)]
    return float(db[0]) if len(db) else float(s0)


# ── honesty check: GPU timeline vs the real CPU render ─────────────────────────
def validate(n_per_style: int = 6, seed: int = 0, only=None) -> dict:
    """For each style: render real routes on the CPU (routes.render_audio, validation only) and the same change
    on the GPU; compare per-tick loudness / low / mid / high (correlation over the change, dB error)."""
    import random
    import torch
    import torchaudio
    from ..library import Library
    from ..playlists import all_playlists
    from ..analysis import cache_key
    from .. import routes
    from . import gpu_render as G
    from .gpu import job, release
    from .seam import SR as MSR, HOP, N_MELS
    rng = random.Random(seed)
    S = struct()
    by_key, lib_by = {}, {}
    for name, folder in all_playlists().items():
        lib = Library.build(folder, os.path.join(HERE, "cache"), progress=lambda m: None, backfill=False, cached_only=True)
        for tr in lib.tracks:
            k = cache_key(tr.path)
            if k in S:
                by_key[k] = tr
                lib_by[tr.title] = tr
    keys = sorted(by_key)
    mel = torchaudio.transforms.MelSpectrogram(MSR, n_fft=2048, hop_length=HOP, n_mels=N_MELS, power=2.0).cuda()
    rep = {}
    PRE = routes.PRE
    styles = [("xfade1", "direct"), ("xfade2", "direct"), ("echo", "direct"), ("game", "direct"), ("punch", "direct"),
              ("mix", "lead"), ("dj", "lead"), ("djverb", "lead"), ("djblend", "lead")] + [(s, "lead") for s in LAYERED]
    styles = [("cut", "direct")] + styles + [("strip2", "lead"), ("strip4", "lead"), ("fill1", "lead")]
    if only:
        styles = [x for x in styles if x[0] in only]
    with job("gpu_routes validate"):
        for style, entry in styles:
            cs, ls, es = [], [], []
            tries = 0
            while len(cs) < n_per_style and tries < 60:
                tries += 1
                ka, kb = rng.sample(keys, 2)
                sa = S[ka]
                t_in = landing(kb, rng)
                if t_in is None:
                    continue
                ok = [d for d in sa["db"] if 30 < d < sa["len"] - 40]
                if not ok:
                    continue
                t_out = float(rng.choice(ok))
                A, B = by_key[ka], by_key[kb]
                cur = {"key": ka, "t0": 0.0, "t1": 1e4, "at": t_out - PRE}
                j = join(cur, ka, kb, t_in, PRE, style, entry, random.Random(tries))
                if j is None:
                    continue
                segs, land, used = j
                if entry == "lead" and style in ("mix", "dj", "djverb", "djblend"):
                    b0 = S[kb]["build_into"].get(round(t_in, 2)) or lead_start(S[kb], t_in, 4)
                    route = {"a": A.title, "t_out": t_out, "b": B.title, "t_in": t_in,
                             "steps": [{"b": B.title, "t_in": b0, "bars": None, "style": used, "until": t_in},
                                       {"b": B.title, "t_in": t_in, "bars": None, "style": "natural"}]}
                elif entry == "lead":
                    L = routes.LEAD_STYLES.get(used, 4)
                    route = {"a": A.title, "t_out": t_out, "b": B.title, "t_in": t_in,
                             "steps": [{"b": B.title, "t_in": lead_start(S[kb], t_in, L), "bars": None, "style": used}]}
                else:
                    route = {"a": A.title, "t_out": t_out, "b": B.title, "t_in": t_in,
                             "steps": [{"b": B.title, "t_in": t_in, "bars": None, "style": used}]}
                try:
                    y, _ = routes.render_audio(lib_by, route)
                except Exception as e:
                    print("  cpu render failed:", used, repr(e)[:120], flush=True)
                    continue
                dur = min(len(y) / routes.SR, land + 6.0)
                yt = torch.from_numpy(y.mean(1)).cuda()
                yt = torchaudio.functional.resample(yt, routes.SR, MSR)
                Pc = mel(yt)[:, :int(dur * G.FPS)].T[None]                           # (1, F, 80) power
                Pg = G.render_batch([segs], dur)[:, :Pc.shape[1]]
                n = min(Pc.shape[1], Pg.shape[1])
                T = int(n / (G.TICK * G.FPS))
                hc, hg = G.features_batch(Pc[:, :n], T)[0], G.features_batch(Pg[:, :n], T)[0]
                a0, a1 = max(0, int((PRE - 1) / G.TICK)), T                         # from just before the change
                c = [float(np.corrcoef(hc[a0:a1, i].cpu(), hg[a0:a1, i].cpu())[0, 1]) for i in range(4)]
                off = float((hc[a0:a1, 0] - hg[a0:a1, 0]).median())
                err = float((hc[a0:a1, :4] - hg[a0:a1, :4] - off).abs().mean())
                cs.append(c)
                es.append(err)
                ls.append(off)
            if cs:
                c = np.nanmean(np.array(cs), 0)
                rep[style] = {"n": len(cs), "corr loud/low/mid/high": [round(float(v), 2) for v in c],
                              "mean |dB err| after level offset": round(float(np.mean(es)), 2)}
                print(style, rep[style], flush=True)
            release()
    json.dump(rep, open(CHECK, "w"), indent=1)
    return rep


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "validate"
    if cmd == "struct":
        if os.path.exists(STRUCT):
            os.remove(STRUCT)
        s = struct()
        print(len(s), "songs;", sum(bool(v["build_into"]) for v in s.values()), "with builds;",
              sum(bool(v["hooks"]) for v in s.values()), "with hooks")
    else:
        print(json.dumps(validate(int(sys.argv[2]) if len(sys.argv) > 2 else 6,
                                  only=sys.argv[3].split(",") if len(sys.argv) > 3 else None), indent=1))
