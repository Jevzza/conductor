"""Builds review/live_sim/site.json for the clip viewer (review/live_sim/index.html). 2026-12-11.

Every live-path snippet (net_director.snippet) with its goal ticks, the crowd curve and game events goal_check uses,
the stem targets and every move the net made - so a clip can be heard and seen together.

    python -m conductor.nn.clip_site
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np

from .goal_check import SIM, _crowd, _events


def _kind(c):
    r, st = c.get("reason", ""), c.get("style") or ""
    if st == "seam" or (c.get("fade") or 0) <= 0.5:
        return "quick fade"
    if "AI_blend" in r:
        return "AI blend"
    if "DJ" in r or "beat-mixed" in r:
        return "DJ mix"
    return "blend"


def build() -> dict:
    clips = []
    for p in sorted(glob.glob(os.path.join(SIM, "*.json")), key=os.path.getmtime, reverse=True):
        if p.endswith("_goals.json") or p.endswith("site.json"):
            continue
        mp3 = p[:-5] + ".mp3"
        gp = p[:-5] + "_goals.json"
        if not os.path.exists(mp3):
            continue
        r = json.load(open(p, encoding="utf-8"))
        tl = np.array(r["timeline"], float)
        t, foe, kills, top, lay, boss = (tl[:, i] for i in range(6))
        dt = float(np.median(np.diff(t)))
        crowd = _crowd(foe, dt)
        ev = _events(t, crowd, kills)
        k = max(1, int(round(0.5 / dt)))
        cues = []
        for c in r["cues"]:
            if not c.get("net") or c.get("action", "play") != "play":
                continue
            m = re.search(r"delay=([\d.]+)s", c.get("cue", ""))
            d = float(m.group(1)) if m else 0.0
            if c["t"] + d < 0:
                continue
            cues.append({"t": round(c["t"], 2), "sw": round(c["t"] + d, 2), "kind": _kind(c),
                         "move": c.get("reason", "").replace("net:", "").replace("_", " "),
                         "to": c.get("cue", "").split("→", 1)[-1].split(" fade=")[0].strip(),
                         "same": bool(c.get("same_song")), "phase": c.get("beat_phase_ms"),
                         "join": c.get("join") or c.get("style")})
        name = os.path.basename(p)[:-5]
        tag = name.rsplit("_", 1)[-1] if re.search(r"_pass\w+$", name) else name
        clips.append({"name": name, "tag": tag, "mp3": os.path.basename(mp3), "recording": r.get("recording"),
                      "mission": r.get("mission"), "t0": r.get("t0"), "minutes": r.get("minutes"),
                      "goals": json.load(open(gp, encoding="utf-8")) if os.path.exists(gp) else None,
                      "t": [round(float(x), 1) for x in t[::k]], "crowd": [round(float(x), 3) for x in crowd[::k]],
                      "foe": [round(float(x), 1) for x in foe[::k]], "kills": [round(float(x), 1) for x in kills[::k]],
                      "top": [round(float(x), 3) for x in top[::k]], "lay": [round(float(x), 3) for x in lay[::k]],
                      "boss": [int(x) for x in boss[::k]], "events": [{"t": e[0], "kind": e[1]} for e in ev],
                      "cues": cues})
    out = {"clips": clips}
    json.dump(out, open(os.path.join(SIM, "site.json"), "w", encoding="utf-8"))
    return out


if __name__ == "__main__":
    o = build()
    print(len(o["clips"]), "clips ->", os.path.join(SIM, "site.json"))
