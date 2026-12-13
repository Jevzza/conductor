"""Move catalogue (2026-12-11, training-only): every natural move the library's songs make inside themselves, from
the song event map - what part goes into what, what the song did in the bars before (drums out, fill, riser, impact
on the downbeat), how the level changed - and how long builds / breakdowns / bridges / risers / drum drop-outs run.
Per genre folder and overall. The net learns moves from this; the review is cache/nn/move_catalogue.json.

  python -m conductor.nn.move_catalogue
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import Counter, defaultdict

import numpy as np

from .seam import HERE
from .song_events import OUT as EVENTS, STEMS_DIR

CAT = os.path.join(HERE, "cache", "nn", "move_catalogue.json")


def build():
    R = pickle.load(open(EVENTS, "rb"))
    moves, tricks, levels = Counter(), defaultdict(Counter), defaultdict(list)
    lengths = defaultdict(list)
    per_genre = defaultdict(Counter)
    for k, r in R.items():
        try:
            g = os.path.basename(os.path.dirname(json.load(open(os.path.join(STEMS_DIR, k + "_callouts.json"),
                                                                encoding="utf-8"))["path"]))
        except (OSError, ValueError, KeyError):
            g = "?"
        for m in r["moves"]:
            mv = f'{m["from"]} -> {m["to"]}'
            moves[mv] += 1
            per_genre[g][mv] += 1
            for d in m["did"] or ["plain section change"]:
                tricks[mv][d] += 1
            levels[mv].append(m["level"][1] - m["level"][0])
        for s in r["sections"]:
            lengths[s[2] + " (bars)"].append(s[3])
        bar = np.median(np.diff([b[0] for b in r["bars"]])) if len(r["bars"]) > 2 else 2.0
        for a, b, ty, _ in r.get("spans", []):
            if ty in ("riser", "bridge", "drums out", "bass out", "melody out"):
                lengths[ty + " (bars)"].append(round((b - a) / bar, 1))
    q = lambda v: {"n": len(v), "median": float(np.median(v)), "p25": float(np.percentile(v, 25)),
                   "p75": float(np.percentile(v, 75))} if v else {"n": 0}
    out = {"songs": len(R),
           "moves": [{"move": mv, "n": n, "level change (median)": round(float(np.median(levels[mv])), 2),
                      "how songs do it": dict(tricks[mv].most_common(5))} for mv, n in moves.most_common()],
           "lengths": {k: q(v) for k, v in sorted(lengths.items())},
           "top moves per genre": {g: dict(c.most_common(6)) for g, c in per_genre.items()}}
    json.dump(out, open(CAT, "w", encoding="utf-8"), indent=1)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    o = build()
    print(o["songs"], "songs,", sum(m["n"] for m in o["moves"]), "natural moves")
    for m in o["moves"][:14]:
        print(f'{m["n"]:5d}  {m["move"]:24s} level {m["level change (median)"]:+.2f}  {m["how songs do it"]}')
    for k, v in o["lengths"].items():
        print(f"  {k:22s} {v}")
