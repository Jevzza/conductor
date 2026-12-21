"""Does a net answer the user's mission marks by itself? (2026-12-17)

Reads a live-path render (net_director snippet: the real director and player on a recorded mission, nothing forced)
and counts, for the marks of that mission, how many got a move of the marked kind arriving at the mark. The marks
training never saw (nn/mark_reward.unseen: the last share of each marked mission) are counted on their own: that is
the number that says whether marking generalises.

    python -m conductor.nn.mark_check <snippet.json> [...]
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

from . import mark_reward as MR

HERE = MR.HERE
# 2026-12-19 training fix, phase A: with CONDUCTOR_CHECKS_1219=1 check() counts by the mark rule training has used since
# the second interview (mark_reward.LOOSE): a move of the marked kind arriving within +/- 1 bar, a drop sorted into "in"
# (into intensity) or "out" (into calm), and the same moves shifted in time as the chance level. A report switch only:
# read when check() is called, never in a net's sidecar, never read by training. Off, check() is exactly as before.
# moves() is left as it is either way (nn/mission_end.check reads it).
_v2 = lambda: os.environ.get("CONDUCTOR_CHECKS_1219", "0") == "1"
POINT = ("hit", "drop", "calm", "build", "song")         # mark kinds that ask for a move at one instant
SHIFTS = (12.0, 17.0, 23.0, 31.0, 41.0, 53.0, 67.0, 83.0)   # s, each way: the time shifts that give the chance level
BUILD_AHEAD = 8.0        # a landing on a build-up part answers a "build" mark this much later (mark_reward.kinds_of)
LAND_S = 0.3             # the part is read this long after a landing (net_director._kinds)
DOWN, SILENT = 0.5, 0.05                                 # a part taken out; all of the music out
WAY_BEFORE_S, WAY_AFTER_S = 4.0, 8.0                      # mark_reward.drop_way


def moves(d: dict) -> list:
    """[(mark kind, arrival in mission seconds)] of everything the net did in one live-path render."""
    out = []
    for c in d.get("cues") or []:
        if not c.get("net"):
            continue
        land = float(c["t"]) + float(c.get("fade") or 0.0)
        m = re.search(r"\[(\w+)/([\w+ ]+)", c.get("cue") or "")
        state, part = (m.group(1), m.group(2).strip()) if m else ("", "")
        if not c.get("same_song"):
            out.append(("song", land))
        if state == "combat" or part in ("peak", "horde", "hot"):
            out.append(("drop", land))
        elif "build" in (state, part):
            out.append(("build", land + 8.0))
        elif state == "explore" or part in ("calm", "bridge"):
            out.append(("calm", land))
    for L in d.get("layers") or []:
        k = str(L.get("what") or L.get("move") or "")
        out.append(("build" if "riser" in k else "hit", float(L["t"]) + float(L.get("in") or 0.0)))
    tl, cols = np.array(d.get("timeline") or [[0, 0, 0, 1, 1, 0]], np.float64), d.get("timeline cols") or []
    if len(cols) >= 5:                                   # a part of the song taken out and brought back; all of it out = no music
        t, top, low = tl[:, 0], tl[:, 3], tl[:, 4]
        down = (top < 0.5) | (low < 0.5)
        for i in range(1, len(t)):
            if down[i] and not down[i - 1]:
                out.append(("calm", float(t[i])))
            if not down[i] and down[i - 1]:
                out.append(("build", float(t[i])))
        out += [("silent", float(x)) for x in t[(top < 0.05) & (low < 0.05)]]
    return out


def check(path: str, tracks: dict | None = None) -> dict:
    """tracks (title -> library Track, for the bar grid) is only read with CONDUCTOR_CHECKS_1219=1."""
    if _v2():                                            # the 2026-12-19 mark rule, as training scores it (mark_reward.LOOSE)
        return _check_v2(path, tracks)
    from .. import moments as M
    d = json.load(open(path, encoding="utf-8"))
    rec = d["recording"] + ".jsonl"
    marks = next((ms for r, ms in MR.by_recording({rec}).items() if r == rec), [])
    marks = [m for m in marks if m["mission"] == int(d["mission"])]
    if not marks:
        return {"render": os.path.basename(path), "marks": 0}
    ev = M._events(os.path.join(HERE, "recordings", rec))
    t0 = [s for s in M._missions(ev) if s[1] - s[0] > 120][int(d["mission"])][0] + float(d.get("t0") or 0.0)
    mv = moves(d)
    by = {k: np.array([a for kk, a in mv if kk == k]) for k in ("hit", "drop", "calm", "build", "song", "silent")}
    new = {id(m) for m in MR.unseen(marks)}
    rows = {"unseen": [], "seen": []}
    for m in marks:
        k, t = m["kind"], float(m["t"]) - t0
        if k in MR.TOL:
            ok = bool(len(by[k]) and np.min(np.abs(by[k] - t)) <= MR.TOL[k])
        elif k == "nothing":
            a, b = t, float(m.get("t_end") or m["t"]) - t0
            ok = bool(len(by["silent"]) and ((by["silent"] >= a) & (by["silent"] <= b)).sum() * 0.1 >= 0.5 * max(1.0, b - a))
        elif k == "keep":
            a, b = t, float(m.get("t_end") or m["t"]) - t0
            ok = not any(a <= x <= b for kk, x in mv if kk != "silent")
        else:
            continue
        rows["unseen" if id(m) in new else "seen"].append((k, ok))
    lo, hi = min(m["t"] for m in marks) - t0 - MR.PAD, max(float(m.get("t_end") or m["t"]) for m in marks) - t0 + MR.PAD
    hm = np.array([float(m["t"]) - t0 for m in marks if m["kind"] == "hit"])
    hits = by["hit"][(by["hit"] >= lo) & (by["hit"] <= hi)]
    share = lambda v: round(float(np.mean([o for _, o in v])), 3) if v else None
    out = {"render": os.path.basename(path), "marks": len(marks),
           "unseen marks answered": share(rows["unseen"]), "unseen marks": len(rows["unseen"]),
           "seen marks answered": share(rows["seen"]), "seen marks": len(rows["seen"]),
           "its hits in the marked stretch": int(len(hits)),
           "of those, on one of your hit marks": int(sum(1 for h in hits if len(hm) and np.min(np.abs(hm - h)) <= MR.TOL["hit"])),
           "by kind (all marks)": {k: f"{sum(o for kk, o in rows['seen'] + rows['unseen'] if kk == k)}/"
                                      f"{sum(1 for kk, _ in rows['seen'] + rows['unseen'] if kk == k)}"
                                   for k in ("hit", "drop", "calm", "build", "song", "nothing", "keep")
                                   if any(kk == k for kk, _ in rows["seen"] + rows["unseen"])}}
    return out


# ── 2026-12-19: the mark rule training uses, with a chance level (the scoreboard always; check() with the switch) ────
def resolve(rec: str):
    """The recording file name (with .jsonl) a render names: renders made as `snippet 2026-12-07_155830 ...` hold the
    name without "darktide_", and check() then found no marks without saying why. None = no such recording."""
    import glob
    name = rec if rec.endswith(".jsonl") else rec + ".jsonl"
    d = os.path.join(HERE, "recordings")
    if rec and os.path.exists(os.path.join(d, name)):
        return name
    c = sorted(os.path.basename(f) for f in glob.glob(os.path.join(d, "darktide_*.jsonl")) if rec and name[:-6] in os.path.basename(f))
    return c[0] if c else None


def arrivals(rep: dict) -> dict:
    """What the net did in one live-path render, as the kinds a mark can ask for and when each ARRIVES, read the way
    training reads its own moves (mark_reward.kinds_of):
      {"hit" | "drop" | "calm" | "build" | "song" | "rest": times (render s), "silent": per-tick mask, "t", "exact"}
    A switch lands at decision + its wait for the bar (+ the blend's length when it leads in). Not the same song =
    "song"; landing on a horde / peak part = "drop"; on a build-up = "build" 8 s on; on a calm part or bridge = "calm";
    on a skirmish part = nothing. A riser = "build" at its start; a hook = nothing; other layers = "hit"; an insert of a
    build-up = "build", of a breakdown = "calm", else "hit". A part of the song taken out = "calm" where it goes, "build"
    where it is back. All of the music out is only the silent mask ("rest" = where it starts).
    exact is False when the render does not log the wait, the blend length or the part: the old estimates are used."""
    from . import goal_check as GC
    c = GC.columns(rep)
    t, mel, lay, drums, part = c["t"], c["mel"], c["lay"], c["drums"], c["part"]
    out = {k: [] for k in POINT + ("rest",)}
    if t is None or not len(t):
        return {k: np.zeros(0) for k in out} | {"silent": np.zeros(0, bool), "t": np.zeros(0), "exact": False}
    exact = part is not None
    part = None if part is None else part.astype(np.int64)
    silent = (mel < SILENT) & (lay < SILENT)
    if part is not None:
        silent = silent | (part == -1)
    for cu in rep.get("cues") or []:
        if not cu.get("net") or cu.get("action", "play") != "play":
            continue
        if cu.get("delay") is not None and "lead" in cu:
            land = float(cu["t"]) + float(cu["delay"]) + (float(cu.get("dur") or 0.0) if cu.get("lead") else 0.0)
        else:
            land, exact = float(cu["t"]) + GC._wait(cu) + float(cu.get("fade") or 0.0), False
        if not cu.get("same_song"):
            out["song"].append(land)
        if part is not None:
            i = int(np.searchsorted(t, land + LAND_S))
            role = int(part[i]) if i < len(t) else -2
            if role >= 4:                                 # feedback.HORDE: horde / peak
                out["drop"].append(land)
            elif role == 2:                               # its build-up: the arrival is where the build ends
                out["build"].append(land + BUILD_AHEAD)
            elif role in (0, 1):                          # calm part / bridge (below feedback.SKIRMISH)
                out["calm"].append(land)
        else:                                             # older renders: the part from the cue text, as moves()
            m = re.search(r"\[(\w+)/([\w+ ]+)", cu.get("cue") or "")
            state, pt = (m.group(1), m.group(2).strip()) if m else ("", "")
            if state == "combat" or pt in ("peak", "horde", "hot"):
                out["drop"].append(land)
            elif "build" in (state, pt):
                out["build"].append(land + BUILD_AHEAD)
            elif state == "explore" or pt in ("calm", "bridge"):
                out["calm"].append(land)
    for L in rep.get("layers") or []:
        a = float(L["t"]) + float(L.get("in") or 0.0)
        nm = str(L.get("move") or "").lower()
        if nm.startswith("layer"):
            if "riser" in nm:
                out["build"].append(a)
            elif "hook" not in nm:
                out["hit"].append(a)                      # hit, big hit, fill, stinger
        elif nm.startswith("insert"):
            out["build" if "build" in nm else "calm" if "breakdown" in nm else "hit"].append(a)
        else:                                             # no candidate name logged
            out["build" if "riser" in str(L.get("what") or "") else "hit"].append(a)
    low = np.minimum(mel, lay) if drums is None else np.minimum(np.minimum(mel, lay), drums)
    for a, b in GC._runs(low < DOWN):
        if silent[a:b].mean() >= 0.5:                     # the music out: neither calm nor a build
            if a > 0:
                out["rest"].append(float(t[a]))
            continue
        if a > 0:
            out["calm"].append(float(t[a]))
        if b < len(t):
            out["build"].append(float(t[b]))
    return {k: np.asarray(v, np.float64) for k, v in out.items()} | {"silent": silent, "t": t, "exact": bool(exact)}


def way_of(t, foe, mark_t: float) -> str:
    """'in' or 'out' for a drop mark that does not say which, by mark_reward.drop_way's rule on the render's own crowd
    column: out when fewer than 6 are near on average over the next 8 s and that is under 60 % of the 4 s before."""
    t, foe = np.asarray(t, np.float64), np.asarray(foe, np.float64)
    if len(t) < 2 or mark_t < t[0] or mark_t > t[-1]:
        return "in"
    dt = float(np.median(np.diff(t)))
    i = min(int(np.searchsorted(t, mark_t)), len(t) - 1)
    aft = foe[i:i + max(1, int(round(WAY_AFTER_S / dt)))]
    if len(aft) < 2:
        return "in"
    before = float(foe[max(0, i - int(round(WAY_BEFORE_S / dt))):i + 1].mean())
    after = float(aft.mean())
    return "out" if after < 6.0 and after < 0.6 * max(before, 1e-6) else "in"


def rows_of(marks: list, t0: float, t, foe) -> list:
    """The marks of one mission on a render's clock: [{kind, t, t_end, way, seen}] (t0 = the render's start on the
    recording's clock). way: the mark's own if it has one, else way_of; seen = training may use it (not in
    mark_reward.unseen, the last share of the mission's marks)."""
    new = {id(m) for m in MR.unseen(marks)}
    out = []
    for m in marks:
        if m["kind"] == "wrong":
            continue
        a = float(m["t"]) - t0
        way = None
        if m["kind"] == "drop":
            way = m["way"] if m.get("way") in ("in", "out") else way_of(t, foe, a)
        out.append({"kind": m["kind"], "t": a, "t_end": float(m.get("t_end") or m["t"]) - t0, "way": way, "seen": id(m) not in new})
    return out


def _credit(marks: list, arr: dict, silent, bars, t, foe, shifts) -> np.ndarray:
    """(marks, shifts): each mark's credit with every move of the render moved by each shift (wrapped around the
    render's length). nan = not judged (the mark lies outside the render, or its kind asks for nothing)."""
    t, sh = np.asarray(t, np.float64), np.asarray(shifts, np.float64)
    out = np.full((len(marks), len(sh)), np.nan)
    if len(t) < 2 or not len(marks):
        return out
    n, dt, t0 = len(t), float(np.median(np.diff(t))), float(t[0])
    T = float(t[-1]) - t0 + dt
    W = {k: t0 + np.mod(np.asarray(arr[k], np.float64)[:, None] - t0 + sh[None, :], T) for k in POINT + ("rest",)}   # (arrivals, shifts)
    every = np.concatenate(list(W.values()), 0)
    steps = np.rint(sh / dt).astype(np.int64)
    silent = np.asarray(silent, bool)
    for i, m in enumerate(marks):
        k, a = m["kind"], float(m["t"])
        b = float(m.get("t_end") or a)
        if a < t0 - 1e-6 or a > float(t[-1]) + dt:
            continue
        if k in POINT:
            if k == "drop":
                way = m.get("way") if m.get("way") in ("in", "out") else way_of(t, foe, a)
                k = "calm" if way == "out" else "drop"       # a drop out is met by going calm (mark_reward.score)
            tol = float(bars.bar(a)) if bars is not None else 2.0
            out[i] = (np.abs(W[k] - a).min(0) <= tol).astype(np.float64) if len(W[k]) else 0.0
        elif k == "nothing":                              # no music: the share of the stretch that is silent
            i0, i1 = int(np.searchsorted(t, a)), int(np.searchsorted(t, b, side="right"))
            if i1 > i0:
                out[i] = silent[(np.arange(i0, i1)[:, None] - steps[None, :]) % n].mean(0)
        elif k == "keep":                                 # leave it: no move of any kind inside
            out[i] = (~((every >= a) & (every <= b)).any(0)).astype(np.float64) if len(every) else 1.0
    return out


def credit(marks: list, arr: dict, silent, bars, t, foe, shift: float = 0.0) -> np.ndarray:
    """(marks,) the 2026-12-19 rule: 1 when a move of the marked kind arrives within one bar of the mark (the bar of
    the song playing there; 2 s when unknown), a drop out counted against calm arrivals; "no music" = the share of the
    stretch that is silent; "leave it" = 1 when nothing arrives inside. shift moves every move by that many seconds."""
    return _credit(marks, arr, silent, bars, t, foe, [float(shift)])[:, 0]


def above_chance(marks: list, arr: dict, silent, bars, t, foe):
    """(credit, chance, credit - chance) per mark. chance = the mean credit with the same moves shifted by +/- SHIFTS s:
    a net that moves often meets a mark by accident, and that is what the shifted moves measure."""
    sh = np.array([0.0] + [s * d for s in SHIFTS for d in (1.0, -1.0)])
    C = _credit(marks, arr, silent, bars, t, foe, sh)
    c0, rest = C[:, 0], C[:, 1:]
    ok = np.isfinite(rest)
    ch = np.where(ok.any(1), np.where(ok, rest, 0.0).sum(1) / np.maximum(1, ok.sum(1)), np.nan)
    return c0, ch, c0 - ch


def judge(d: dict, marks: list, t0: float, tracks: dict | None = None) -> dict:
    """The marks of the render's mission (recording clock, t0 = the render's start on it) against what the net did."""
    from . import goal_check as GC
    c = GC.columns(d)
    t, foe = c["t"], c["foe"]
    arr = arrivals(d)
    bars = GC.Bars(d.get("cues") or [], tracks)
    rows = rows_of(marks, t0, t, foe)
    c0, ch, df = above_chance(rows, arr, arr["silent"], bars, t, foe)
    ok = np.isfinite(df)
    seen = np.array([r["seen"] for r in rows], bool)
    kind = np.array([r["kind"] for r in rows], object)
    mean = lambda v, q: round(float(v[q].mean()), 3) if q.any() else None
    part = lambda q: {"n": int((q & ok).sum()), "answered": mean(c0, q & ok), "chance": mean(ch, q & ok), "above chance": mean(df, q & ok)}
    un, se = part(~seen), part(seen)
    ways = [r["way"] for r in rows if r["kind"] == "drop"]
    return {"marks": len(rows), "not judged (outside the render)": int((~ok).sum()),
            "landings": "exact" if arr["exact"] else "approximate: this render does not log the wait, the blend length or the part",
            "unseen marks": un["n"], "unseen marks answered": un["answered"], "unseen chance": un["chance"],
            "unseen above chance": un["above chance"],
            "seen marks": se["n"], "seen marks answered": se["answered"], "seen chance": se["chance"],
            "seen above chance": se["above chance"],
            "drop marks in / out": [sum(w == "in" for w in ways), sum(w == "out" for w in ways)],
            "by kind (all marks)": {k: part(kind == k) for k in POINT + ("nothing", "keep") if (kind == k).any()}}


def _check_v2(path: str, tracks: dict | None = None) -> dict:
    from .. import moments as M
    d = json.load(open(path, encoding="utf-8"))
    out = {"render": os.path.basename(path),
           "rule": "2026-12-19: a move of the marked kind within +/- 1 bar; a drop is in or out; chance = the same moves shifted in time"}
    rec = resolve(str(d.get("recording") or ""))
    if rec is None:
        return out | {"marks": 0, "why": f"no recording file matches '{d.get('recording')}'"}
    marks = next((ms for r, ms in MR.by_recording({rec}).items() if r == rec), [])
    marks = [m for m in marks if m["mission"] == int(d["mission"])]
    if not marks:
        return out | {"marks": 0, "why": f"no marks for {rec} mission {d['mission']}"}
    ev = M._events(os.path.join(HERE, "recordings", rec))
    t0 = M._missions(ev, end=False)[int(d["mission"])][0] + float(d.get("t0") or 0.0)
    return out | judge(d, marks, t0, tracks)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for p in sys.argv[1:]:
        print(json.dumps(check(p), indent=1))
