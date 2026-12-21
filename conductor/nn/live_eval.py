"""Goal ticks from the REAL app, in real time, silent (2026-12-12).

The user only trusts what the real model does live ("renders sound different from the real model"). This plays a
recorded mission through the unmodified app (conductor.live_replay: bridge events written at the pace they happened),
with a silent real-time audio clock instead of the sound card, logs what the app actually did (stem levels, every cue)
and scores it with goal_check - no offline render anywhere. Takes as long as the mission. Runs beside the watch page
(its own lock port, events, status files).

    python -m conductor.nn.live_eval <model.pt> <recording-substring> <mission> [<mission> ...] [--tag name]
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(HERE, "review", "live_eval")


def run(model: str, rec: str, mission: int, tag: str, minutes: float | None = None) -> dict:
    from .. import moments as M
    from . import goal_check
    path = next(f for f in sorted(glob.glob(os.path.join(HERE, "recordings", "darktide_*.jsonl"))) if rec in f)
    span = [s for s in M._missions(M._events(path)) if s[1] - s[0] > 120][mission]
    if minutes:
        span = (span[0], min(span[1], span[0] + 60 * minutes))
    d = os.path.join(HERE, "cache", "live_eval", f"{tag}_m{mission}")
    os.makedirs(d, exist_ok=True)
    ev = os.path.join(d, "eval.jsonl")
    job = {"from": 0.0, "rec": path, "vt0": span[0], "model": os.path.abspath(model), "playlist": "",
           "eval": ev, "until": span[1], "live_dir": d}
    subprocess.run([sys.executable, "-m", "conductor.live_replay", "--json", json.dumps(job)], cwd=HERE,
                   env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    rows, cues, moments = [], [], []
    for line in open(ev, encoding="utf-8"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        r["t"] = r["t"] - span[0]
        if r["t"] < 0 or r["t"] > span[1] - span[0]:
            continue
        (rows if r["k"] == "row" else moments if r["k"] == "moment" else cues).append(r)
    rows.sort(key=lambda r: r["t"])
    tl, last = [], -1.0
    for r in rows:                                   # one row per 0.1 s of game time
        if r["t"] - last >= 0.099:
            tl.append([round(r["t"], 2), r["foe"], r["kills"], r["top"], r["lay"], r["boss"]])
            last = r["t"]
    try:
        missed = sum("MISSED" in l for l in open(os.path.join(d, "app.log"), encoding="utf-8", errors="replace"))
    except OSError:
        missed = 0
    os.makedirs(OUT, exist_ok=True)
    name = f"{tag}_{os.path.basename(path)[9:-6]}_m{mission}"
    rep = {"mp3": name + " (live, silent)", "recording": os.path.basename(path), "mission": mission, "t0": 0,
           "minutes": round((span[1] - span[0]) / 60, 1), "errors": 0, "missed joins": missed, "cues": cues, "moments": moments,
           "timeline": tl, "timeline cols": ["t", "foe_20", "kills_5s", "top", "layer", "boss"], "model": model,
           "source": "real app, real time (conductor.nn.live_eval)"}
    jp = os.path.join(OUT, name + ".json")
    json.dump(rep, open(jp, "w", encoding="utf-8"), indent=1, default=float)
    g = goal_check.check(jp)
    from .. import routes
    LAYER = routes.LAYER_STYLES | set(k for k in (c.get("join") for c in cues) if str(k or "").startswith("gen"))
    rs = [str(c.get("reason", "")) for c in cues if str(c.get("reason", "")).startswith("net:")]
    mix = {"song switches": sum(not c.get("same_song") for c in cues if str(c.get("reason", "")).startswith("net:")),
           "in-song moves": sum(bool(c.get("same_song")) for c in cues if str(c.get("reason", "")).startswith("net:")),
           "in-song layered": sum(bool(c.get("same_song")) and str(c.get("join") or "") in LAYER for c in cues),
           "kinds": {k: rs.count(k) for k in sorted(set(rs))}}
    g["remix"] = mix
    rep["remix"] = mix
    json.dump(rep, open(jp, "w", encoding="utf-8"), indent=1, default=float)
    print("remix:", json.dumps(mix), flush=True)
    print(goal_check.show(g) if hasattr(goal_check, "show") else json.dumps(g, indent=1), flush=True)
    return g


if __name__ == "__main__":
    a = sys.argv[1:]
    tag = "eval"
    if "--tag" in a:
        i = a.index("--tag")
        tag = a[i + 1]
        a = a[:i] + a[i + 2:]
    mins = None
    if "--minutes" in a:
        i = a.index("--minutes")
        mins = float(a[i + 1])
        a = a[:i] + a[i + 2:]
    model, rec, missions = a[0], a[1], [int(x) for x in a[2:]] or [0]
    for m in missions:
        run(model, rec, m, tag, mins)
