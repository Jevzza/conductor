"""Game moments in three tiers, and the quick moves that answer them (2026-12-14, pass 16).

User: "we need to have two different classifications for events ... Everything can't be treated with the same weight."
  major  - first horde after a calm stretch, the horde cleared back to calm, a boss: song changes, long blends, anything
  medium - grabbed / mutant charge, thrown (burster, ogryn), down, elites, a new kind of special, a crowd mid-fight:
           a short insert or a layer within ~2 s
  minor  - a special seen, a kill burst, a crowd on its way, freed, stepping away and back: "layer on the hits ... the hooks
           and any sort of audio clips that have been brought out of the song", now and then, or nothing

The moments are the live ones (reflex.Moments, the same detector, run over each recording), so training and the game agree.
The quick moves are on the net's own list (conductor_net.candidates with CONDUCTOR_TIERS=1):
  layer   one of the song's own pieces laid on top: a hit (next beat), a big hit (next bar), a drum fill into the bar,
          a riser into a bar ~2-4 s away, its hook over 1-2 bars with the melody pulled back
  insert  the song ducks over half a second into the bar, another part of the same song (its intense part, its build-up or
          a breakdown) plays on top for 1 or 2 bars, then the song comes back
Neither ties the net up for long: a layer not at all, an insert for its bars.
"""
from __future__ import annotations

import json
import collections
import os
import pickle

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STEMS = os.path.join(HERE, "cache", "stems")
CACHE = os.path.join(HERE, "cache", "nn", "moments")
ON = os.environ.get("CONDUCTOR_TIERS", "0") == "1"
TIERS = ("major", "medium", "minor")
GROUPS = (("crowd", "back", "boss", "horde"), ("grabbed", "down", "dead"), ("thrown", "special new", "felled"), ("elites", "felled elite"), ("coming",),
          ("cleared", "beaten"), ("special", "kills", "freed", "up", "moved on", "long enough"))
GROUP_NAMES = ("big", "hurt", "blast", "elites", "coming", "cleared", "small")
LAYERS = ("hit", "big hit", "fill", "riser", "hook", "stinger")   # stinger: the song's own downed / died moment
INSERTS = tuple((tag, L) for tag in ("hot", "build", "breakdown") for L in (1, 2))
N_MOVES = len(LAYERS) + len(INSERTS)
NOW_S = 3.0                       # a moment this recent is "now"
# 2026-12-22 (audit): the list named the next bar from 0.15 s on, the player (reflex.play_net) needs 0.6 s for an insert or a hook
# and 0.18 s for a hit, so those landed a bar later than the net was told (5 % of all moments missed by it), and a hook over a
# running blend was on offer and refused. CONDUCTOR_LEAD_TIMES=1: the player's own times. It changes the list, so the game's too:
# in the net's switch file. Off (the default): as before.
LEAD_TIMES = os.environ.get("CONDUCTOR_LEAD_TIMES", "0") == "1"
LEAD_HIT, LEAD_CUT, LEAD_FILL, FILL_MORE = 0.18, 0.6, 0.1, 2.5         # reflex: LEAD; _next(c, "bar", 0.6); the fill's own test
VERSION = 3                                # 2: specials / elites only within 15 m (reflex.CLOSE); every moment kept
#                                            3: the recordings' rounded clocks repaired (moments._declock); + "felled"


# ── moments ─────────────────────────────────────────────────────────────────────────────────────────────────
def timeline(rec: str) -> list:
    """[(game time, name, tier)] of a recording, reflex.Moments fed its events in order (ticked every 0.1 s)."""
    from .. import moments as MO
    from ..reflex import Moments
    path = rec if os.path.isabs(rec) else os.path.join(HERE, "recordings", rec)
    f = os.path.join(CACHE, os.path.basename(path) + ".pkl")
    stamp = (VERSION, os.path.getsize(path), os.path.getmtime(path))
    if os.environ.get("CONDUCTOR_KILL_MOMENTS", "0") == "1" or os.environ.get("CONDUCTOR_MARKS", "0") == "1":
        from . import mark_reward as MR                # training with the user's marks: its own timelines
        stamp += (os.environ.get("CONDUCTOR_KILL_MOMENTS", "0"), MR.signature() if MR.ON else "")
        f = f[:-4] + ".marks.pkl"
        if os.environ.get("CONDUCTOR_KILL_STANDOUT", "0") == "1":   # 2026-12-21: only specials that stand out (reflex.py)
            from ..reflex import STAND_S, STAND_LESSER
            stamp += ("standout", STAND_S, STAND_LESSER)
            f = f[:-4] + ".standout.pkl"
    if os.environ.get("CONDUCTOR_HORDE_COUNT", "0") == "1":   # 2026-12-21: hordes from the enemy counts (reflex.py)
        from ..reflex import BEATEN_S, horde_of
        stamp += ("horde 2", BEATEN_S, str(sorted(horde_of().items())))
        f = f[:-4] + ".horde.pkl"
    if os.environ.get("CONDUCTOR_MISSION_END", "0") == "1":   # 2026-12-18: the stretches run on through the results screen
        stamp += ("mission end",)
        f = f[:-4] + ".end.pkl"
    if os.path.exists(f):
        s_, out = pickle.load(open(f, "rb"))
        if s_ == stamp:
            return out
    ev = MO._events(path)
    out = []
    for a, b in MO._missions(ev):
        m, nt = Moments(), a
        m.hist = collections.deque()              # 2026-12-15: the live one keeps 64 - training lost long missions' early moments
        for t, e in ev:
            if t < a or t > b:
                continue
            while nt <= t:
                m.tick(nt)
                nt += 0.1
            m.add(e.kind, dict(e.data), t)
        out += list(m.hist)
    os.makedirs(CACHE, exist_ok=True)
    pickle.dump((stamp, out), open(f, "wb"))
    return out


def recent(tl: list, t: float, back: float = 12.0) -> list:
    """[(seconds ago, name, tier)] of the moments in the `back` s up to t."""
    return [(round(t - x, 2), n, r) for x, n, r in tl if 0.0 <= t - x <= back]


def live(hist, now: float) -> list:
    return recent(list(hist), now)


def now_moment(mo: list):
    """The moment the music should be answering now: the weightiest of the last NOW_S s (latest of those). None = none."""
    c = [x for x in mo or () if x[0] <= NOW_S]
    if not c:
        return None
    return min(c, key=lambda x: (TIERS.index(x[2]), x[0]))


COLS = ["moment major", "moment medium", "moment minor", "moment age"] + [f"moment {g}" for g in GROUP_NAMES] + \
    ["since accent", "layer", "insert"] + [f"layer {k}" for k in LAYERS]


def moment_cols(m) -> np.ndarray:
    v = np.zeros(len(COLS), np.float32)
    x = now_moment(m.get("mo"))
    if x is not None:
        v[TIERS.index(x[2])] = 1
        v[3] = 1.0 - x[0] / NOW_S
        g = next((i for i, gs in enumerate(GROUPS) if x[1] in gs), len(GROUPS) - 1)
        v[4 + g] = 1
    v[4 + len(GROUPS)] = min(1.0, float(m.get("since_accent", 1e9)) / 120.0)
    return v


# ── the song's pieces ───────────────────────────────────────────────────────────────────────────────────────
_CO: dict = {}


def pieces(key: str) -> dict:
    """{"hit": (t, len), "fill": (t, len), "riser": (t, len)} from the song's marked callouts (as accents.py cuts them)."""
    if key not in _CO:
        out = {}
        try:
            cj = json.load(open(os.path.join(STEMS, key + "_callouts.json"), encoding="utf-8"))
            cs = cj["callouts"]
        except (OSError, ValueError, KeyError):
            cj, cs = {}, []
        from .. import accents as AC, pathmap
        if AC.crash_on() and cj.get("path") and os.path.exists(pathmap.local(cj["path"])):     # 2026-12-17: hits are crashes of the song
            try:
                cr = AC.crashes(cj["path"])
            except Exception:
                cr = []
            if cr:
                out["crash"] = (float(cr[0]["t"]), float(cr[0]["lead"]))
        imp = sorted((c for c in cs if c["type"] == "impact"), key=lambda c: -float(c.get("score", 0)))
        if imp:
            out["hit"] = (float(imp[0]["t"]), 1.0)
        fl = [c for c in cs if c["type"] == "fill" and 0.3 <= float(c["end"]) - float(c["t"]) <= 2.5]
        if fl:
            out["fill"] = (float(fl[0]["t"]), float(fl[0]["end"]) - float(fl[0]["t"]))
        rs = [c for c in cs if c["type"] == "riser" and float(c.get("len") or 0) >= 1.5]
        if rs:
            out["riser"] = (float(rs[0]["t"]), float(rs[0]["len"]))
        _CO[key] = out
    return _CO[key]


_ST: dict = {}


def stingers(key: str) -> dict:
    """{"downed": {"t", "len", "file"}, "died": ...}: the song's own dramatic moments (stingers.py picks them)."""
    if key not in _ST:
        try:
            _ST[key] = json.load(open(os.path.join(HERE, "cache", "stingers", key + ".json"), encoding="utf-8")).get("stingers") or {}
        except (OSError, ValueError):
            _ST[key] = {}
    return _ST[key]


def _flat(v):
    return [(-1e5, v), (1e5, v)]


def _sung(key: str, t_src: float, length: float) -> bool:
    """Singing in an insert's cut window (vocals.insert_sung, as the live player asks). Unknown song file: not sung."""
    try:
        cj = json.load(open(os.path.join(STEMS, key + "_callouts.json"), encoding="utf-8"))
        from .. import vocals
        return vocals.insert_sung(type("T", (), {"path": cj["path"]})(), t_src, length) if cj.get("path") else False
    except (OSError, ValueError, KeyError):
        return False


def moves(m, rng) -> list:
    """The N_MOVES quick moves for this moment: (name, segments, route, seams, change_t, None, "layer" / "insert").
    A move the song can't make here is a "(none here, stays)" row, so every moment has the same list."""
    from . import conductor_net as CN, gpu_routes as GR
    DEC = CN.DEC
    pre, cur = [dict(s) for s in m["pre"]], m["cur"]
    key, p = m["key"], m["pdec"]
    st = GR.struct().get(key)
    rate = float(cur.get("rate", 1.0))
    stay = lambda nm, lab: (f"{nm} (none here, stays)", pre + [dict(cur, t1=1e4)], {"kind": "keep", "steps": [], "layers": []},
                            [0.0, DEC], DEC, None, lab)
    out = []
    if st is None or len(st["db"]) < 8:
        return [stay(f"layer {k}", "layer") for k in LAYERS] + [stay(f"insert {L} bar {tag}", "insert") for tag, L in INSERTS]
    db, beats = np.asarray(st["db"], np.float64), np.asarray(st["beats"], np.float64)
    bar = float(np.median(np.diff(db)))
    x_of = lambda s: DEC + (s - p) / rate                       # song time -> clip time
    nb = beats[beats >= p + (LEAD_HIT if LEAD_TIMES else 0.15) * rate]
    xb = x_of(float(nb[0])) if len(nb) and x_of(float(nb[0])) - DEC <= 2.0 else None
    bar_at = lambda lead: next((x_of(float(d)) for d in db[db >= p + lead * rate][:1] if x_of(float(d)) - DEC <= 5.0), None)
    xd = bar_at(LEAD_HIT if LEAD_TIMES else 0.15)
    xc = bar_at(LEAD_CUT) if LEAD_TIMES else xd                 # a piece cut from the song: a hook, an insert
    in_blend = LEAD_TIMES and any(r[0] == "blend" and r[2] > DEC for r in m.get("runs") or ())   # running, or waiting for its bar
    pc = pieces(key)
    from . import state_in as SI
    over_blend = SI.insert_over_blend(m, DEC)       # off (the default): nothing below differs from before

    def lay(name, x0, seg, cur_g=None, land=None):
        a = dict(cur, t1=1e4, **({"gains": cur_g} if cur_g else {}))
        route = {"kind": "layer", "steps": [], "layers": [{"name": "accent " + name, "t0": x0, "t1": seg["t1"]}]}
        return (name, pre + [a, seg], route, [0.0, x0], x0 if land is None else land, None, "layer")

    def crash(name, x, ring):
        """The song's crash landing on x: every part of it, the beat before swelling in, ringing for `ring` s."""
        t, lead = pc["crash"]
        lead = min(lead, max(0.05, x - DEC - 0.02))
        return lay(name, x - lead, {"key": key, "t0": x - lead, "t1": x + ring, "at": t - lead, "fade_in": lead,
                                    "fade_out": 0.75 * ring}, land=x)
    # hit: drums + bass of the song's hardest impact, on the next beat
    if "crash" in pc and xb is not None:
        out.append(crash("layer hit", xb, 2.0))
    elif "hit" in pc and xb is not None:
        t = pc["hit"][0]
        out.append(lay("layer hit", xb, {"key": key, "t0": xb, "t1": xb + 0.5, "at": t, "fade_in": 0.02, "fade_out": 0.5,
                                         "gains": {"top": _flat(0.0)}}))
    else:
        out.append(stay("layer hit", "layer"))
    if "crash" in pc and xd is not None:
        out.append(crash("layer big hit", xd, 2.6))
    elif "hit" in pc and xd is not None:                          # big hit: on the bar, longer, louder
        t = pc["hit"][0]
        out.append(lay("layer big hit", xd, {"key": key, "t0": xd, "t1": xd + 1.0, "at": t, "fade_in": 0.02, "fade_out": 1.2,
                                             "gains": {"top": _flat(0.0), "drums": _flat(1.4), "bass": _flat(1.4)}}))
    else:
        out.append(stay("layer big hit", "layer"))
    fb = db[db >= p + LEAD_FILL * rate][:2]
    if LEAD_TIMES:                                               # the player: over the next whole bar, into the bar line after it
        if "fill" in pc and len(fb) == 2 and not in_blend and x_of(float(fb[1])) - DEC <= pc["fill"][1] + FILL_MORE:
            (t, L), x1 = pc["fill"], x_of(float(fb[1]))
            L = min(L, x1 - DEC)
            x0 = max(DEC, x_of(float(fb[0])))
            g = {"drums": [(x0 - 0.02, 1.0), (x0, 0.0), (x1 - 0.01, 0.0), (x1, 1.0)]}
            out.append(lay("layer fill", x1 - L, {"key": key, "t0": x1 - L, "t1": x1, "at": t + pc["fill"][1] - L, "fade_in": 0.02, "fade_out": 0.03,
                                                  "gains": {"top": _flat(0.0), "bass": _flat(0.0)}}, g, land=x1))
        else:
            out.append(stay("layer fill", "layer"))
    elif "fill" in pc and xd is not None and xd - DEC >= pc["fill"][1] - 0.05:   # the song's own drums make room for it
        t, L = pc["fill"]
        g = {"drums": [(xd - L - 0.05, 1.0), (xd - L, 0.0), (xd - 0.01, 0.0), (xd, 1.0)]}
        out.append(lay("layer fill", xd - L, {"key": key, "t0": xd - L, "t1": xd, "at": t, "fade_in": 0.02, "fade_out": 0.03,
                                              "gains": {"top": _flat(0.0), "bass": _flat(0.0)}}, g))
    else:
        out.append(stay("layer fill", "layer"))
    land = [x for x in (x_of(float(d)) for d in db[(db >= p + 1.3 * rate) & (db <= p + 5.0 * rate)])]
    if "riser" in pc and land:                                   # a riser into a bar ~2.5 s away
        t, L = pc["riser"]
        xr = min(land, key=lambda x: abs(x - DEC - 2.5))
        d = min(L, xr - DEC - 0.1)
        out.append(lay("layer riser", xr - d, {"key": key, "t0": xr - d, "t1": xr, "at": t + L - d, "fade_in": 0.3,
                                               "fade_out": 0.05, "gains": {"drums": _flat(0.0), "bass": _flat(0.0)}}))
    else:
        out.append(stay("layer riser", "layer"))
    hk = [h for h in st.get("hooks") or [] if abs(h[0] - p) >= 8.0]
    xd_ = xd
    xd = xc                                                      # (from here on: the pieces cut from the song)
    if hk and xd is not None and not in_blend:                  # its hook over the next 1-2 bars, the melody pulled back
        h = hk[rng.randrange(len(hk))]
        L = min(float(h[1]), 2 * bar)
        g = {"top": [(xd - 0.3, 1.0), (xd, 0.3), (xd + L, 0.3), (xd + L + 0.4, 1.0)]}
        out.append(lay(f"layer hook @{h[0]:.2f}s {L:.2f}s", xd, {"key": key, "t0": xd, "t1": xd + L, "at": float(h[0]),
                                                                  "fade_in": 0.05, "fade_out": 0.4,
                                                                  "gains": {"drums": _flat(0.0), "bass": _flat(0.0)}}, g))
    else:
        out.append(stay("layer hook", "layer"))
    # stinger: the song's own downed / died moment over the music, on the bar (the net decides when, 2026-12-14)
    sb = stingers(key)
    want = "died" if any(x[1] == "dead" for x in (m.get("mo") or [])) else "downed"
    s = sb.get(want) or sb.get("died" if want == "downed" else "downed")
    xd = xd_
    if s and xd is not None:
        L = float(s.get("len", 3.0))
        g = {k: [(xd - 0.05, 1.0), (xd, 0.9), (xd + L, 0.9), (xd + L + 0.9, 1.0)] for k in ("drums", "bass", "top")}
        out.append(lay(f"layer stinger {want} @{float(s['t']):.2f}s", xd, {"key": key, "t0": xd, "t1": xd + L, "at": float(s["t"]) - 0.02,
                                                                          "fade_in": 0.005, "fade_out": 0.6}, g))
    else:
        out.append(stay("layer stinger", "layer"))
    # inserts: duck into the bar over half a second, another part of the song on top for 1-2 bars, back
    targets = {"hot": GR.fight_landing(key, rng, p, True) or GR.fight_landing(key, rng, p) or GR.landing(key, rng, up=True),
               "build": next((float(s[0]) for s in sorted(st["sec"], key=lambda s: rng.random())
                              if s[2] == "build" and abs(s[0] - p) >= 6 and s[1] - s[0] >= 4), None),
               "breakdown": GR.landing(key, rng, up=False)}
    xd = xc
    for tag, L in INSERTS:
        t_in = targets.get(tag)
        if t_in is None or xd is None or abs(t_in - p) < 6.0:
            out.append(stay(f"insert {L} bar {tag}", "insert"))
            continue
        j = int(np.argmin(np.abs(db - t_in)))
        t_in = float(db[j]) if abs(db[j] - t_in) <= 0.5 else float(t_in)
        if over_blend and _sung(key, round(t_in, 2), L * bar):   # live refuses a sung piece over a blend (reflex._over_blend_ok)
            out.append(stay(f"insert {L} bar {tag}", "insert"))
            continue
        dur = L * bar / rate
        g = {s: [(xd - 0.5, 1.0), (xd, 0.2), (xd + dur, 0.2), (xd + dur + 0.3, 1.0)] for s in ("drums", "bass", "top")}
        role = GR.role_at(st, t_in + 0.05)
        seg = {"key": key, "t0": xd, "t1": xd + dur, "at": t_in, "rate": rate, "fade_in": 0.5, "fade_out": 0.3, "eqp": True}
        route = {"kind": "layer", "steps": [], "layers": [{"name": "insert", "t0": xd - 0.5, "t1": xd + dur}]}
        pre_i = pre
        if over_blend:      # CONDUCTOR_INSERT_OVER_BLEND: the live duck is on the whole mix, the running blend's own parts too
            pre_i = [dict(s, gains={k: SI._mul((s.get("gains") or {}).get(k), g[k]) for k in g}) if s.get("t1", 0) > xd - 0.5 else s
                     for s in pre]
        out.append((f"insert {L} bar {tag} -> @{t_in:.2f}s {role}", pre_i + [dict(cur, t1=1e4, gains=g), seg], route,
                    [0.0, xd], xd, None, "insert"))
    return out


def move_cols(c) -> np.ndarray:
    """The move's own columns of COLS (layer / insert / which layer); zeros for every other move."""
    v = np.zeros(len(COLS), np.float32)
    if c[6] in ("layer", "insert") and not c[0].endswith("stays)"):
        v[COLS.index(c[6])] = 1
        if c[6] == "layer":
            k = next((k for k in sorted(LAYERS, key=len, reverse=True) if c[0].startswith("layer " + k)), None)
            if k:
                v[COLS.index("layer " + k)] = 1
    return v
