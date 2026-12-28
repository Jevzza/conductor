"""2026-12-21 user: "we need to teach the net what is heard during the blend so that it knows what the intensity is", "we should
never hear a different level of intensity when we're trying to stay within the same level".

What a move sounds like from the decision to its landing, every STEP s: calm (0), in between (1) or intense (2). The strongest
thing playing counts: the end of an intense part running into its calm part under another intense part still sounds intense.

  CONDUCTOR_HEARD=1   moves + four net inputs (live: in the switch file). A blend that stays at the same intensity may have any
                      length, as long as nothing else is heard on the way: clean(). Needs CONDUCTOR_SHORT_LOOPS=1.

A part's own label decides (explore / bridge calm, skirmish in between, horde / peak intense). A build is judged by ear: its
seconds against the song's own calm and intense parts (the library's per-second energy, which the app has for every song)."""
from __future__ import annotations

import os
import pickle

import numpy as np

ON = os.environ.get("CONDUCTOR_HEARD", "0") == "1"
STEP = 0.25
SPAN_S = 16.0             # the inputs' full scale
TOL_S = 0.6               # s of another intensity that nobody hears as one (section lines and bar lines differ by 0.3)
CARRY = 0.4               # a part is heard as itself while its drums or bass are at least this loud
LOW, HIGH = 0.35, 0.6     # a build's second: below = calm, above = intense (0 = the song's calm parts, 1 = its intense parts)
KIND = {"explore": 0, "bridge": 0, "skirmish": 1, "horde": 2, "peak": 2}
COLS = ("heard intense", "heard between", "heard calm", "heard wrong")
MAX_TRIES = 6
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENERGY = os.path.join(HERE, "cache", "nn", "song_energy.pkl")
_E = None


def _energy(key: str, st: dict):
    """The song's per-second energy: its own structure entry, or the side file (songs prepared before 2026-12-21)."""
    global _E
    if st.get("en") is not None:
        return st["en"]
    if _E is None:
        _E = pickle.load(open(ENERGY, "rb")) if os.path.exists(ENERGY) else {}
    return _E.get(key)


def build_energy() -> int:
    """The side file, for every known song of every registered playlist."""
    from ..analysis import cache_key
    from ..playlists import all_playlists
    from . import gpu_routes as GR
    from .song_prep import _library
    S, out = GR.struct(), {}
    for folder in all_playlists().values():
        if os.path.isdir(folder):
            for t in _library(folder).tracks:
                k = cache_key(t.path)
                if k in S and k not in out:
                    out[k] = np.asarray(t.energy, np.float32)
    tmp = ENERGY + ".tmp"
    pickle.dump(out, open(tmp, "wb"))
    os.replace(tmp, ENERGY)
    return len(out)


def kinds(key: str, st: dict) -> np.ndarray:
    """0 / 1 / 2 for every STEP s of the song."""
    if st.get("_kinds") is not None:
        return st["_kinds"]
    n = int(np.ceil(float(st["len"]) / STEP)) + 1
    t = np.arange(n) * STEP
    out, en = np.zeros(n, np.int8), _energy(key, st)
    e = None if en is None or not len(en) else np.interp(t, np.arange(len(en)) + 0.5, np.asarray(en, np.float64))
    if e is not None:                                         # a beat's dip is not a change of intensity
        w = int(2.0 / STEP) | 1
        e = np.convolve(np.pad(e, w // 2, mode="edge"), np.ones(w) / w, "valid")
    masks = [((t + 0.05 >= a) & (t + 0.05 < b), role, float(x)) for a, b, role, x in st["sec"]]
    pick = lambda want: np.concatenate([e[q] for q, r, _ in masks if KIND.get(r) == want] or [np.zeros(0)]) if e is not None else np.zeros(0)
    calm, hot = pick(0), pick(2)
    lo = float(np.median(calm)) if len(calm) else 0.45
    hi = float(np.median(hot)) if len(hot) else max(0.75, lo + 0.2)
    if not len(calm):
        lo = min(lo, hi - 0.2)
    for q, role, x in masks:
        if role in KIND:
            out[q] = KIND[role]
        elif role == "build":
            v = (e[q] if e is not None else np.full(int(q.sum()), x)) - lo
            v = v / max(hi - lo, 0.1)
            out[q] = np.where(v >= HIGH, 2, np.where(v < LOW, 0, 1))
    st["_kinds"] = out
    return out


def kind_at(key: str, st: dict, t) -> np.ndarray:
    k = kinds(key, st)
    return k[np.clip(np.round(np.asarray(t, np.float64) / STEP).astype(int), 0, len(k) - 1)]


def heard(segs, ts) -> np.ndarray:
    """What is heard at clip times ts: 0 / 1 / 2, -1 where nothing carries."""
    from . import gpu_routes as GR
    S, ts = GR.struct(), np.asarray(ts, np.float64)
    out = np.full(len(ts), -1, np.int8)
    for s in segs:
        st = S.get(s["key"])
        t0, t1 = float(s.get("t0", 0.0)), float(s.get("t1", 1e4))
        fi, fo = float(s.get("fade_in") or 0.0), float(s.get("fade_out") or 0.0)
        on = (ts >= t0 - fi - 1e-6) & (ts < t1 + fo)
        if st is None or not on.any():
            continue
        env = np.ones(len(ts))
        if fi > 0:
            env = np.minimum(env, np.clip((ts - (t0 - fi)) / fi, 0, 1))
        if fo > 0:
            env = np.minimum(env, np.clip((t1 + fo - ts) / fo, 0, 1))
        g = s.get("gains") or {}
        lane = lambda n: np.interp(ts, [p[0] for p in g[n]], [p[1] for p in g[n]]) if g.get(n) else np.ones(len(ts))
        beat, top = np.maximum(lane("drums"), lane("bass")) * env, lane("top") * env
        x = float(s["at"]) + (ts - t0) * float(s.get("rate", 1.0) or 1.0)
        k = kind_at(s["key"], st, x)
        # its melody alone: never more than in between
        v = np.where(beat >= CARRY, k, np.where(top >= CARRY, np.minimum(k, 1), -1))
        out = np.where(on & (x >= 0) & (x < float(st["len"])), np.maximum(out, v), out)
    return out


def path(m: dict, c):
    """(what is heard every STEP s from the decision to the landing, the intensity now, the one it lands on), or None."""
    from . import gpu_routes as GR
    from .conductor_net import DEC
    S, segs, key, ct = GR.struct(), c[1], c[5] or m["key"], float(c[4])
    land = next((s for s in reversed(segs[len(m["pre"]):]) if s.get("t1", 1e9) >= 1e3 and s["key"] == key), None)
    if land is None or key not in S or m["key"] not in S:
        return None
    t = float(land["at"]) + (ct - float(land["t0"])) * float(land.get("rate", 1.0) or 1.0)
    h = heard(segs, np.arange(DEC, max(ct, DEC + STEP), STEP) + STEP / 2)
    return h, int(kind_at(m["key"], S[m["key"]], float(m["pdec"]) + STEP)), int(kind_at(key, S[key], t + 2 * STEP))


def seconds(p) -> list:
    """COLS in seconds. Wrong = outside the intensities the move goes between (the same on both ends: any other one)."""
    h, a, b = p
    lo, hi = min(a, b), max(a, b)
    return [float((h == k).sum()) * STEP for k in (2, 1, 0)] + [float(((h >= 0) & ((h < lo) | (h > hi))).sum()) * STEP]


def is_clean(m, c) -> bool:
    p = path(m, c)
    return p is not None and seconds(p)[3] <= TOL_S


def landings(key: str, want: int, near=None, bars=(4, 8)) -> list:
    """Bar lines `bars` bars inside this song's parts of the wanted intensity, so the lead-in is that part itself. At least 8 s
    of it left. The part starting nearest to `near` first."""
    from . import gpu_routes as GR
    st, out = GR.struct().get(key), []
    if st is None:
        return out
    db = np.asarray(st["db"], np.float64)
    for a, b, role, _ in st["sec"]:
        if KIND.get(role) != want:
            continue
        i = int(np.searchsorted(db, float(a) - 0.3))
        out += [(abs(float(a) - near) if near is not None else 0.0, n, float(db[i + n])) for n in bars
                if i + n < len(db) and db[i + n] + 8.0 <= float(b)]
    return [t for _, _, t in sorted(out)]


SWAP_ERR_S = 0.05         # the two beats are this close at the bar line where they change hands


def beat_swap(rng, sa, pa: float, rate: float, sb, b0: float, L: int):
    """A blend for beats that can't lock, with no bar without drums (gpu_routes.handover has several): the old drums and bass play
    until a bar line of the new song where the two beats happen to meet, and the new ones take over there. The old melody
    leaves over the bars before it, the new one rises after it: no two beats, no melody over the other song's beat. None: the
    beats meet on no bar line of this blend."""
    from .. import routes
    if abs(rate - 1.0) > 1e-6:                                   # a nudged song eases into its speed: no exact meeting point
        return None
    beats, db = np.asarray(sa["beats"], np.float64), np.asarray(sb["db"], np.float64)
    i0 = int(np.argmin(np.abs(db - b0))) if len(db) else 0
    good = []
    for n in range(2, L):
        if i0 + n >= len(db) or len(beats) < 2:
            break
        x = pa + (db[i0 + n] - b0) * rate                       # the old song's time at the new song's bar line n
        err = float(np.abs(beats - x).min()) / max(rate, 1e-6)
        if err <= SWAP_ERR_S:
            good.append(n)
    if not good:
        return None
    n = rng.choice(good)
    w = 2 if n >= 3 and rng.random() < 0.6 else 1                # the old melody's way out, bars; it is gone at n
    s = routes.gen_name({"L": L, "a": [n, n, n - w], "b": [n, n, n], "fade": [0, 0, w, 0, 0, rng.choice((1, 2))], "hook": (0, 0),
                         "loud": 0, "trail": 0, "ramp": 0, "eq": routes.knob_sample(rng)})
    routes.register_gen(s)
    return s


def clean(m: dict, cands: list):
    """(cands, the rows that are fine at any length). Every blend that leaves and lands at the same intensity: as it is when
    nothing else is heard on the way; else the same blend landing inside a part of that intensity."""
    import random
    import zlib
    from . import gpu_routes as GR
    from .conductor_net import DEC, SONG_CHANGE, _route_of
    out, fine, npre = [], set(), len(m["pre"])
    for i, c in enumerate(cands):
        key = c[5]
        name = c[0]
        blend = key is not None and not name.endswith("stays)") and (c[6] in SONG_CHANGE or c[6].startswith("in-song ")) and float(c[4]) > DEC + 0.5
        p = path(m, c) if blend else None
        if p is None or p[1] != p[2]:
            out.append(c)
            continue
        if seconds(p)[3] <= TOL_S:
            fine.add(i)
            out.append(c)
            continue
        a0 = c[1][npre] if len(c[1]) > npre else {}
        tj = float(a0.get("t1", 1e4))
        got = None
        if tj < 1e3:
            land = next(s for s in reversed(c[1][npre:]) if s.get("t1", 1e9) >= 1e3 and s["key"] == key)
            t_was = float(land["at"]) + (float(c[4]) - float(land["t0"])) * float(land.get("rate", 1.0) or 1.0)
            peak = GR.at_peak(key, t_was + 0.05)
            tg = [t for t in landings(key, p[2], t_was) if (key != m["key"] or abs(t - float(m["pdec"])) >= 6.0)
                  and (not peak or GR.at_peak(key, t + 0.05))]
            rng = random.Random(zlib.crc32(f"{m.get('src', m['key'])}|{float(m['pdec']):.2f}|heard|{i}".encode()))
            for t_in in tg[:MAX_TRIES]:
                j = GR.join(dict(m["cur"]), m["key"], key, t_in, tj, "layer*", "lead", rng)
                if j is None or not GR.is_lead(j[2]) or j[1] - tj > 19.9:
                    continue
                pre = [dict(s) for s in m["pre"]]
                new = f"{name.split('[', 1)[0].rstrip() if '[' in name else c[6]} [{j[2]}]"
                if key != m["key"]:
                    from .conductor_net import _meta
                    new += f" -> {_meta()[key]['title'][:36]} @{t_in:.0f}s"
                else:
                    new += f" {'hot' if p[2] else 'calm'} -> @{t_in:.0f}s {GR.role_at(GR.struct()[key], t_in)}"
                r = _route_of(j[2], "lead", tj, j[1])
                n = (new, pre + j[0], dict(r, steps=[]) if key == m["key"] else r, [0.0, j[1]], j[1], key, c[6])
                if is_clean(m, n):
                    got = n
                    break
        if got is not None:
            fine.add(i)
        out.append(got or c)
    return out, fine


if __name__ == "__main__":
    print(build_energy(), "songs")
