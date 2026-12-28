"""How well does the net see enemies coming? The tracked number (2026-12-23 user: "how are we getting more accurate at
predicting when the enemies and the crowds are going to show up ... that should be a metric that we track").

Measured per mission recorded AFTER the foresight was trained (it never saw them), or on the recordings named:
  seen coming   share of new crowds (7+ within 20 m after 4 s without) it warned of 2-10 s ahead: time for a build and a drop
  right         share of its warnings followed by a new crowd within 10 s
  a 10 min      warnings per 10 minutes
  rank          AUC of "a new crowd within 5 s / 10 s" (0.5 = guessing, 1 = perfect)
The hand rule (enemies' own arrival time, eta_10) is scored beside it. Warnings use one fixed level (--level, default 0.5), so a
later foresight is compared at the same level AND at the same number of warnings as the hand rule.

    python -m conductor.nn.foresee_check [--model models/foresee.pt] [--since 2026-12-15] [--level 0.5]
      -> prints the table and adds a line to cache/nn/foresee_history.jsonl
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import time

import numpy as np

from . import foresee as FS
from .seam import HERE

HIST = os.path.join(HERE, "cache", "nn", "foresee_history.jsonl")
EARLY, LATE = 2.0, 10.0


def rows(path: str) -> dict | None:
    """One recording as foresee.build makes it."""
    import torch
    ev = FS._read(path)
    if len(ev) < 500:
        return None
    fd, k, X, fl, raw, now = FS.Feed(), 0, [], [], [], ev[0][0]
    while now <= ev[-1][0]:
        while k < len(ev) and ev[k][0] <= now:
            fd.add(*ev[k])
            k += 1
        X.append(fd.row(now))
        q, g = fd.flags(), fd.p.get
        fl.append([q["horde"], q["boss"], q["caught"], q["hub"], q["mid"], q["foe"]])
        raw.append([g("foe_20", 0), g("eta_10", 99), g("eta_20", 99), g("foe_coming", 0),
                    sum(1 for x in fd.near if x[1] == "special" and x[0] > now - FS.TICK and x[3] <= 30),
                    g("player_attack_intensity", 0), g("kills_5s", 0), g("minion_counter_global", 0)])
        now += FS.TICK
    fl, raw = np.array(fl, bool), np.array(raw, np.float32)
    if not (fl[:, 5] & ~fl[:, 3]).any():
        return None
    y, ok = FS._targets(fl, raw)
    return {"name": os.path.basename(path), "x": torch.from_numpy(np.stack(X)), "y": y, "ok": ok, "raw": raw, "live": ~fl[:, 3]}


def warned(r: dict, on) -> dict:
    f = FS._fires(on, r["live"])
    a = FS._arrivals(r["raw"][:, 0], r["live"])
    T = FS.TICK
    lead = [max([(i - j) * T for j in f if EARLY <= (i - j) * T <= LATE] or [0.0]) for i in a]
    return {"new": len(a), "seen": sum(v > 0 for v in lead), "leads": [v for v in lead if v > 0], "warn": len(f),
            "good": sum(any(0 < (i - j) * T <= LATE for i in a) for j in f), "min": float(r["live"].sum() * T / 60)}


def total(ws: list) -> dict:
    s = lambda k: sum(w[k] for w in ws)
    ld = [v for w in ws for v in w["leads"]]
    return {"new crowds": s("new"), "seen coming": round(s("seen") / max(1, s("new")), 3), "right": round(s("good") / max(1, s("warn")), 3),
            "a 10 min": round(10 * s("warn") / max(1e-6, s("min")), 1), "lead s": round(float(np.median(ld)), 1) if ld else None}


def check(model: str, since: str, level: float = 0.5, note: str = "", hold: bool = False) -> dict:
    """hold: only the held-out missions (cache/nn/holdout.json), which no foresight since 2026-12-23 learns from."""
    import torch
    only = set(json.load(open(os.path.join(HERE, "cache", "nn", "holdout.json"), encoding="utf-8"))["hold"]) if hold else None
    fs = [f for f in glob.glob(os.path.join(HERE, "recordings", "darktide_2*.jsonl")) if (re.search(r"\d{4}-\d\d-\d\d", f) or [""])[0] >= since
          and (only is None or os.path.basename(f) in only)]
    rs = [r for r in map(rows, sorted(fs)) if r]
    if not rs:
        return {"why": "no recordings since " + since}
    ck = torch.load(model, map_location="cpu", weights_only=False)
    st = ck.get("state", ck)
    nf = st["inp.0.weight"].shape[1] // 2
    m = FS.net(d=st["inp.0.weight"].shape[0], nf=nf, nout=st["out.3.weight"].shape[0]).cuda()
    m.load_state_dict(st)
    m.eval()
    P = [FS.read(m, r["x"] if nf == FS.NF else torch.from_numpy(FS.legacy(r["x"].numpy()))).numpy() for r in rs]
    i5, i10 = FS.YES.index("arrival 5s"), FS.YES.index("arrival 10s")
    out = {"when": time.strftime("%F %T"), "model": os.path.basename(model), "note": note, "since": since, "held out only": hold, "recordings": len(rs), "level": level}
    for n, i in (("rank 5s", i5), ("rank 10s", i10)):
        ok = np.concatenate([r["ok"][:, i] for r in rs])
        yy = np.concatenate([r["y"][:, i] for r in rs])[ok] > 0
        out[n] = round(FS._auc(yy, np.concatenate([p[:, i] for p in P])[ok]), 3)
        out[n + " hand rule"] = round(FS._auc(yy, -np.concatenate([r["raw"][:, 1] for r in rs])[ok]), 3)
    calm = [r["raw"][:, 0] < FS.CROWD for r in rs]
    out["hand rule"] = total([warned(r, c & (r["raw"][:, 1] <= 5)) for r, c in zip(rs, calm)])
    at = lambda lv: total([warned(r, c & (p[:, i10] >= lv)) for r, c, p in zip(rs, calm, P)])
    out["foresight"] = at(level)
    lv = min(np.arange(0.05, 0.96, 0.05), key=lambda v: abs(at(v)["a 10 min"] - out["hand rule"]["a 10 min"]))
    out["foresight, as many warnings as the hand rule"] = dict(at(lv), level=round(float(lv), 2))
    out["per recording"] = {r["name"][9:26]: at_ for r, at_ in ((r, total([warned(r, c & (p[:, i10] >= level))])) for r, c, p in zip(rs, calm, P))}
    with open(HIST, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = sys.argv[1:]
    opt = lambda n, d: a[a.index(n) + 1] if n in a else d
    from .gpu import job
    with job("foresee check", need_mb=1500):
        print(json.dumps(check(opt("--model", os.path.join(HERE, "models", "foresee.pt")), opt("--since", "2026-12-15"),
                               float(opt("--level", 0.5)), opt("--note", ""), "--hold" in a), indent=1))
