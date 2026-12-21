"""The user's mission marks (review/mark.html) as training rows (2026-12-16).

The user watches a mission's footage with the music Conductor played and marks the instants where the music should
have done something. Each mark is on the telemetry recording's own clock (the "t" of recordings/<recording>.jsonl),
so it joins straight onto the game strip the net sees at that moment.

    from conductor.nn.marks import load_marks
    for m in load_marks():
        m["recording"], m["mission"], m["t"], m["kind"], m["verdicts"], m["audition"]

Kinds
  hit      a hit should land at t
  drop     the song's drop should land at t
  build    a build-up should arrive at t (so it starts before)
  calm     the music should calm down at t
  song     the song should change at t
  nothing  NO MUSIC from t to t_end: the music fades out before t, is silent, and comes back after t_end
           (2026-12-17; marks made before then meant the same - the label was "nothing should happen here")
  keep     the song is left playing as it is from t to t_end (no move at all)
  wrong    the move Conductor made at move["t"] was wrong; reason = too early / too late / wrong kind /
           should not have happened (may be missing)

Auditions (conductor/mark_audition.py): Conductor played the mission with the marks as orders and the user said of
each attempt "yes, that's it" or "no". They are kept beside the marks, never inside the marks file:
  <recording>_m<k>.audition.json   the last audition: what was tried for every mark, how close it landed
  <recording>_m<k>.verdicts.json   every verdict given, with the move that was tried (name, kind, where it landed,
                                   the net's score, the song and game at that moment)
Each mark comes back with
  verdicts  [{verdict: "yes" | "no", mark_t, kind, attempt, land, err, rank, of, tried: {...}, model, seed, at}]
            every verdict given on this mark (also on where it stood before it was moved: see mark_t / kind)
  verdict   the latest verdict that belongs to the mark as it stands now (same kind, same time), else None
  audition  the last audition's result for the mark as it stands now: {status: "done" | "failed", ...}, else None
"""
from __future__ import annotations

import glob
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MARKS = os.path.join(HERE, "review", "marks")
_SIDE = (".audition.json", ".verdicts.json")


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def load_marks(folder: str = MARKS) -> list:
    """Every mark of every marked mission, oldest recording first:
    {recording, mission, t, kind, id, video_t, note, created, edited} + t_end (nothing), move / reason (wrong),
    + verdicts, verdict, audition (see above; empty / None when the mark was never auditioned).
    recording is the file name without ".jsonl"; mission is the index into moments._missions of that recording."""
    out = []
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        if path.endswith(_SIDE):
            continue
        d = _load(path)
        if not isinstance(d, dict):
            continue
        rec, mi = d.get("recording"), d.get("mission")
        if not rec or mi is None or not isinstance(d.get("marks"), list):
            continue
        stem = path[:-len(".json")]
        vd = (_load(stem + ".verdicts.json") or {}).get("verdicts") or []
        au = _load(stem + ".audition.json") or {}
        used = {o.get("id"): o for o in au.get("marks_used") or []}
        for m in d["marks"]:
            if not isinstance(m.get("t"), (int, float)) or not m.get("kind"):
                continue
            mine = [v for v in vd if v.get("mark") == m.get("id")]
            same = [v for v in mine if v.get("kind") == m["kind"] and abs(float(v.get("mark_t") or -1e9) - float(m["t"])) < 0.02]
            u = used.get(m.get("id"))
            cur = u is not None and u.get("kind") == m["kind"] and abs(float(u.get("t", -1e9)) - float(m["t"])) < 0.02
            out.append(dict(m, recording=str(rec), mission=int(mi), verdicts=mine,
                            verdict=same[-1]["verdict"] if same else None,
                            audition=(au.get("results") or {}).get(m.get("id")) if cur else None))
    return out


def load_verdicts(folder: str = MARKS) -> list:
    """Every verdict as one training row: {recording, mission, mark, kind, mark_t, verdict, tried, ...}."""
    out = []
    for path in sorted(glob.glob(os.path.join(folder, "*.verdicts.json"))):
        d = _load(path) or {}
        for v in d.get("verdicts") or []:
            out.append(dict(v, recording=d.get("recording"), mission=d.get("mission")))
    return out


if __name__ == "__main__":
    rows = load_marks()
    print(len(rows), "marks,", sum(1 for r in rows if r["verdict"]), "with a verdict")
    for r in rows:
        print(r["recording"], r["mission"], f"{r['t']:.2f}", r["kind"], r.get("reason", ""), r.get("note", ""), r["verdict"] or "")
