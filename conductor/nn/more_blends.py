"""More ways to make each join, and which ones it used lately (2026-12-25). CONDUCTOR_MORE_BLENDS=1, live too: in the switch file.

The user, 2026-12-25: "we're not presenting it with more options for different blends" and "I would always want to favor a more
seamless blend that sounds cooler over just straight up variety. But all of the options ... should be as flexible as possible".
Measured that day on 885 landings in a fight: a landing had about five blends on offer, each one random draw, against a one-bar
drum fill that always works. With 1 / 4 / 16 other draws the fill sounded best in 61 / 36 / 21 % of them. So:

  extra()   N_MORE more rows: the landings inside this song that are already in the list, joined in more ways.
            Same rules for how long and how clean a blend must be as the rows they stand beside. The net chooses.
  used      one more input a move: this very blend was just used (1) .. WINDOW_S ago or never (0).
  repeat()  training only: a move costs up to W_REPEAT for that. Small on purpose: about half the spread between two draws of a
            blend at one landing, so it settles near-ties and never beats a join that is clearly better.
"""
from __future__ import annotations

import os
import random
import re
import zlib

ON = os.environ.get("CONDUCTOR_MORE_BLENDS", "0") == "1"
W_REPEAT = float(os.environ.get("CONDUCTOR_W_REPEAT", "0.25") or 0)
WINDOW_S, KEEP_S, TRIES = 90.0, 300.0, 5
COL = "blend used lately"
# (how it is drawn, the label of its row): three landings inside the song x eight ways. Not for song changes: those have ~45 rows
# already and two tempos seldom lock, so ten more rows found nothing better there (+0.001 against +0.020 inside the song).
IN = [("layer*", "in-song AI blend")] * 3 + [("short", "in-song AI blend")] * 3 + [("strip", "in-song riser build")] * 3 + \
     [("layer*", "in-song AI blend")] * 3 + [("dj*", "in-song DJ swap on the drop")] * 3 + [("short", "in-song AI blend")] * 3 + \
     [("layer*", "in-song AI blend")] * 3 + [("short", "in-song AI blend")] * 3
SONG = []                                          # (extra() can do songs too: five rows are one more way into each on offer)
N_MORE = len(IN) + len(SONG) if ON else 0
NAMED = ("fill1", "strip2", "strip4", "dj", "djverb", "djblend", "mix", "basscarry4", "basscarry8", "rhyfirst4", "rhyfirst8",
         "drumbridge4", "drumbridge8", "straight")


def style_of(c) -> str | None:
    """What a move's join is, by name ("straight" = a plain bar-line join); None: it joins nothing."""
    if c[0].endswith("stays)") or c[5] is None or c[6] in ("keep", "stem remix", "layer", "insert"):
        return None
    w = re.search(r"\[([^\]]+)\]", c[0])
    return w.group(1) if w else "straight"


def worn(m: dict, style: str | None) -> float:
    """1 = this very blend was just used, 0 = not within WINDOW_S. m["used"] = [(style, seconds ago)]."""
    if style is None:
        return 0.0
    return min(1.0, sum(max(0.0, 1.0 - float(ago) / WINDOW_S) for s, ago in m.get("used") or () if s == style))


def synth(m: dict) -> None:
    """Training, a decision that knows nothing of what was used before it: two in three get a made-up history."""
    r = random.Random(zlib.crc32(f"{m.get('src')}|{float(m.get('pdec', 0)):.2f}|used".encode()))
    m["used"] = [(r.choice(NAMED), r.uniform(4.0, 1.3 * WINDOW_S)) for _ in range(r.choice((1, 2, 3)))] if r.random() < 0.67 else []


def _stay(m, label):
    from .conductor_net import DEC
    return (f"{label} (no other blend here, stays)", [dict(s) for s in m["pre"]] + [dict(m["cur"], t1=1e4)],
            {"kind": "keep", "steps": [], "layers": []}, [0.0, DEC], DEC, None, label)


def _spots(m, cands):
    """([(tag, t_in, tj)] inside the song, [(song, t_in, tj)]): the landings the list already holds, each once."""
    from .conductor_net import SONG_CHANGE
    npre, own, other = len(m["pre"]), {}, {}
    for c in cands:
        if c[0].endswith("stays)") or c[5] is None or len(c[1]) <= npre or not (c[6].startswith("in-song ") or c[6] in SONG_CHANGE):
            continue
        land = next((s for s in reversed(c[1][npre:]) if s.get("t1", 0) >= 1e3 and s["key"] == c[5]), None)
        tj = float(c[1][npre].get("t1", 1e4))
        if land is None or tj >= 1e3:
            continue
        t_in = float(land["at"]) + (float(c[4]) - float(land["t0"])) * float(land.get("rate", 1.0) or 1.0)
        if c[6] in SONG_CHANGE:
            other.setdefault(c[5], (c[5], t_in, tj))
        else:
            tag = next((t for t in ("hot", "calm", "loop") if f" {t} -> " in c[0]), "loop")
            own.setdefault(round(t_in, 1), (tag, t_in, tj))
    return list(own.values())[:3], list(other.values())[:5]


def extra(m: dict, cands: list) -> list:
    """The N_MORE rows for one moment (candidates' tuple layout; the same labels in the same places at every moment)."""
    from . import gpu_routes as GR, ahead as AH, heard as HD
    from .conductor_net import _route_of, _meta
    from ..routes import short_sample
    st, key, pre, cur = GR.struct().get(m["key"]), m["key"], m["pre"], m["cur"]
    own, other = _spots(m, cands) if st is not None else ([], [])
    had = {(c[5], style_of(c)) for c in cands}                              # (a plan already in the list says nothing new)
    out = []
    for i, (kind, label) in enumerate(IN + SONG):
        inside = i < len(IN)
        spots = own if inside else other
        got = None
        if spots:
            who, t_in, tj = spots[i % len(spots)] if inside else spots[(i - len(IN)) % len(spots)]
            kb = key if inside else who
            same = inside and AH.stays_same(m, st, t_in)
            up = inside and not same and not AH.LP.hot(GR.role_at(st, float(m["pdec"])))
            how = "short" if up and kind in ("layer*", "dj*") else kind       # fast up, long down (ahead.shorten)
            rng = random.Random(zlib.crc32(f"{m.get('src', key)}|{float(m['pdec']):.2f}|more|{i}".encode()))
            for _ in range(TRIES):
                style = short_sample(rng, rng.choice((1, 2))) if how == "short" else rng.choice(("strip2", "strip4")) if how == "strip" else how
                j = GR.join(dict(cur), key, kb, t_in, tj, style, "lead", rng)
                if j is None or j[1] - tj > 19.9:
                    continue
                tail = f" {who} -> @{t_in:.0f}s {GR.role_at(st, t_in + 0.05)}" if inside else f" -> {_meta()[kb]['title'][:36]} @{t_in:.0f}s"
                c = (f"{label} [{j[2]}]{tail}", [dict(s) for s in pre] + j[0],
                     dict(_route_of(j[2], "lead", tj, j[1]), **({"steps": []} if inside else {})), [0.0, j[1]], j[1], kb, label)
                if (kb, style_of(c)) in had and j[2].startswith("gen"):
                    continue
                if HD.ON:                                                    # leaves and lands at one intensity: nothing else heard on the way
                    p = HD.path(m, c)
                    if p is not None and p[1] == p[2] and not HD.is_clean(m, c):
                        continue
                got = c
                break
        out.append(got or _stay(m, label))
        if got:
            had.add((got[5], style_of(got)))
    return out


def repeat(used, w: float | None = None):
    """What a repeat costs in training. used: the moves' COL input."""
    return -(W_REPEAT if w is None else w) * used


def mix(cues) -> dict:
    """{blend: times} of the net's own switches in a render's cues (generated plans by their length)."""
    out = {}
    for q in cues:
        if q.get("net") and q.get("action") != "layer":
            k = (q.get("join") or "straight").split("_")[0]
            out[k] = out.get(k, 0) + 1
    return out
