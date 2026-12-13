"""The last seconds of the game as the Conductor net reads them: one row every STEP s -> a 0.4 s strip.

Shared by training (moments.py, nn/) and the live net (net_director.py), so both see the same thing. Small on purpose:
it ships with the drop-in, moments.py (the trainer's clip maker) doesn't.
"""
from __future__ import annotations

PRE_S, POST_S = 10.0, 20.0
STEP = 0.2


def _presence(states: dict, params: dict) -> float:
    """app.py presence(): 0 = nobody near .. 1 = in the thick of it."""
    if states.get("music_game_state") != "mission":
        return 1.0
    g = params.get
    cl = lambda x: max(0.0, min(1.0, x))
    p = max(cl(g("foe_20", 0) / 12), cl((25 - g("foe_nearest", 999)) / 20), cl((12 - g("eta_5", 99)) / 10), cl(g("foe_40", 0) / 35))
    if states.get("music_combat") not in (None, "None"):
        p = max(p, 0.75)
    return p


def _strip(rows, i, vo, hits=None):
    """hits(rows, i) -> [(t, kind, strength, label)]: extra marks for the trainer page (moments._hits)."""
    j0, j1 = i - int(PRE_S / STEP), i + int(POST_S / STEP)
    t0 = rows[i]["t"] - PRE_S
    seg = rows[j0:j1 + 1:2]                              # every 0.4 s
    marks = []
    for a, b in zip(rows[j0:j1], rows[j0 + 1:j1 + 1]):
        if a["combat"] != b["combat"]:
            marks.append({"t": round(b["t"] - t0, 2), "what": f"game music: {b['combat'] if b['combat'] not in (None, 'None') else 'none'}"})
        if a["obj"] != b["obj"]:
            marks.append({"t": round(b["t"] - t0, 2), "what": f"objective: {b['obj'] if b['obj'] not in (None, 'None') else 'ended'}"})
    try:
        for t_, k_, s_, lb in (hits(rows, i) if hits else ()):
            marks.append({"t": t_, "what": lb})
    except Exception:
        pass
    return {"t0": 0.0, "dur": PRE_S + POST_S, "moment": PRE_S,
            "t": [round(r["t"] - t0, 2) for r in seg], "game": [r["game"] for r in seg], "director": [r["dir"] for r in seg],
            "foe20": [r["foe20"] for r in seg], "eta5": [min(30.0, r["eta5"]) for r in seg],
            "kills": [r.get("kills", 0) for r in seg], "intensity": [round(r.get("inten", 0), 1) for r in seg],
            "tension": [round(r.get("tens", 0), 3) for r in seg],
            "presence": [round(r["p"], 3) for r in seg], "level": [round(r["pe"], 3) for r in seg], "rest": [bool(r["rest"]) for r in seg],
            "marks": marks,
            "vo": [{"t": round(v["t"] - t0, 2), "speaker": v["speaker"], "category": v["category"], "line": v["line"][-60:]}
                   for v in vo if t0 <= v["t"] <= t0 + PRE_S + POST_S]}
