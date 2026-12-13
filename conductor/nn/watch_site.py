"""Builds review/live_sim/watch.json for the watch page (review/live_sim/watch.html). 2026-12-11.

The gameplay video (OBS) with the net's live-path render synced over it, and everything the net decided:
every decision tick (move urge vs threshold, cooldown, the top candidates and their scores, the stem outputs),
every move it made, the crowd curve, game events (answered within 2 s or not), specials, game states, goal ticks.

    python -m conductor.nn.watch_site <recording-substring> <mission>:<tag>:<trace.jsonl> ...
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

from .goal_check import SIM, ANSWER_S, _crowd, _events, check
from .clip_site import _kind
from .. import moments as M

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATE_GROUPS = ("music_combat", "music_objective", "music_objective_progression", "event_category", "music_zone",
                "player_state", "music_game_state")


def _video(span0, span1):
    best = None
    for line in open(os.path.join(HERE, "recordings", "obs.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        if e.get("vt0") is None:
            continue
        v0, v1 = e["vt0"], e["vt0"] + (e["end"] - e["start"])
        ov = min(v1, span1) - max(v0, span0)
        if ov > 0 and (best is None or ov > best[0]):
            best = (ov, e["file"], e["vt0"], v1 - v0)
    return best


def clip(rec: str, mission: int, tag: str, trace: str) -> dict:
    path = next(f for f in sorted(glob.glob(os.path.join(HERE, "recordings", "darktide_*.jsonl"))) if rec in f)
    ev_all = M._events(path)
    span = [s for s in M._missions(ev_all) if s[1] - s[0] > 120][mission]
    name = f"live_{os.path.basename(path)[9:-6]}_m{mission}_0s_{tag}"
    r = json.load(open(os.path.join(SIM, name + ".json"), encoding="utf-8"))
    g = check(os.path.join(SIM, name + ".json"))
    tl = np.array(r["timeline"], float)
    t, foe, kills, top, lay, boss = (tl[:, i] for i in range(6))
    dt = float(np.median(np.diff(t)))
    crowd = _crowd(foe, dt)
    k = max(1, int(round(0.5 / dt)))
    # audible moves as goal_check counts them (switches + stem moves) -> which events were answered
    stem_t, ref, last = [], (top[0], lay[0]), -1e9
    for i in range(1, len(t)):
        if max(abs(top[i] - ref[0]), abs(lay[i] - ref[1])) >= 0.2 and t[i] - last >= 2.0:
            stem_t.append(float(t[i]))
            ref, last = (top[i], lay[i]), t[i]
    cues = []
    for c in r["cues"]:
        if not c.get("net") or c.get("action", "play") != "play":
            continue
        import re
        m = re.search(r"delay=([\d.]+)s", c.get("cue", ""))
        d = float(m.group(1)) if m else 0.0
        cues.append({"t": round(c["t"], 2), "sw": round(c["t"] + d, 2), "kind": _kind(c),
                     "move": c.get("reason", "").replace("net:", "").replace("_", " "),
                     "to": c.get("cue", "").split("→", 1)[-1].split(" fade=")[0].strip(), "cue": c.get("cue", ""),
                     "same": bool(c.get("same_song")), "phase": c.get("beat_phase_ms"), "fade": c.get("fade"),
                     "join": c.get("join") or c.get("style"), "song_s": c.get("song_s"), "song_len": c.get("song_len")})
    move_t = sorted([c["t"] for c in cues] + stem_t)
    evs = []
    def onset(e):                                          # as goal_check (G2)
        i = int(np.searchsorted(t, e[0]))
        if e[1] == "kill burst":
            return e[0]
        j = i - 1
        if e[1] == "surge":
            while j > 0 and crowd[j] > 1.0 and t[i] - t[j] < 4.0:
                j -= 1
        else:
            while j > 0 and crowd[j] < 2.5 and t[i] - t[j] < 4.0:
                j -= 1
        return float(t[j])
    for e in _events(t, crowd, kills):
        ok = any(onset(e) <= mt <= e[0] + ANSWER_S for mt in move_t)
        evs.append({"t": round(float(e[0]), 1), "kind": e[1], "ok": bool(ok)})
    # game side: specials near, states, other game events (recording clock -> clip clock)
    s0, s1 = span[0], span[1]
    specials, states, other = [], [], []
    for line in open(path, encoding="utf-8"):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        tt = d.get("t")
        if tt is None or not (s0 <= tt <= s1):
            continue
        ct = round(tt - s0, 1)
        if d.get("k") == "game":
            if d.get("event") == "enemy_near":
                specials.append([ct, d.get("breed", "?"), d.get("dist"), d.get("kind")])
            else:
                other.append([ct, {k_: v for k_, v in d.items() if k_ not in ("k", "seq", "t")}])
        elif d.get("k") == "state" and d.get("group") in STATE_GROUPS:
            states.append([ct, d["group"], d.get("value")])
        elif d.get("k") == "vo" and d.get("category", "").startswith("mission"):
            other.append([ct, {"vo": d.get("speaker"), "line": d.get("line", "")[-60:]}])
    tr = []
    if trace and os.path.exists(trace):
        for line in open(trace, encoding="utf-8"):
            d = json.loads(line)
            d["t"] = round(d["t"] - s0, 2)
            if d["t"] >= -1:
                tr.append(d)
    v = _video(s0, s1)
    return {"name": name, "tag": tag, "mp3": name + ".mp3", "recording": os.path.basename(path),
            "mission": mission, "span": [s0, s1], "goals": g,
            "video": None if v is None else {"file": v[1], "vt0": v[2], "dur": round(v[3], 1),
                                             "off": round(v[2] - s0, 2)},   # music time = video time + off
            "t": [round(float(x), 1) for x in t[::k]], "crowd": [round(float(x), 3) for x in crowd[::k]],
            "foe": [round(float(x), 1) for x in foe[::k]], "kills": [round(float(x), 1) for x in kills[::k]],
            "top": [round(float(x), 3) for x in top[::k]], "lay": [round(float(x), 3) for x in lay[::k]],
            "boss": [int(x) for x in boss[::k]], "events": evs, "stem_moves": [round(x, 1) for x in stem_t],
            "cues": cues, "trace": tr, "specials": specials, "states": states, "other": other[:3000]}


if __name__ == "__main__":
    rec, specs = sys.argv[1], sys.argv[2:]
    out = {"clips": []}
    for s in specs:
        m, tag, trace = s.split(":", 2)
        out["clips"].append(clip(rec, int(m), tag, trace))
    p = os.path.join(SIM, "watch.json")
    json.dump(out, open(p, "w", encoding="utf-8"), default=float)
    for c in out["clips"]:
        print(c["name"], "video", c["video"], "trace", len(c["trace"]), "cues", len(c["cues"]), "events", len(c["events"]))
    print("->", p, os.path.getsize(p) // 1024, "KB")
