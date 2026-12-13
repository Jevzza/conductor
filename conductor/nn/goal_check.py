"""The goals tick list (docs/goals.md) on a live-path render (net_director.snippet). 2026-12-10.

User: "When we're going through this data, are we achieving these things? Tick, tick, tick."

  python -m conductor.nn.goal_check [snippet.json]     default: the newest review/live_sim/*.json
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIM = os.path.join(HERE, "review", "live_sim")
ANSWER_S = 2.0


def _crowd(foe, dt):
    """selftrain.crowd_curve on a foe_20 series (0-3): vs the rolling 15 s peak (>= 8), 12+ near = full,
    drops in ~0.5 s, builds over ~4 s."""
    from .selftrain import CROWD_PEAK_S, CROWD_MIN_PEAK, FOLLOW_DOWN, FOLLOW_UP
    n = max(1, int(CROWD_PEAK_S / dt))
    pk = np.array([max(CROWD_MIN_PEAK, float(foe[max(0, k - n):k + 1].max())) for k in range(len(foe))])
    tgt = np.maximum(np.clip((foe / pk - 0.3) / 0.2, 0, 1), np.clip((foe - 6) / 6, 0, 1))
    out, v = np.zeros(len(tgt)), float(tgt[0])
    for k, t in enumerate(tgt):
        v = max(t, v - FOLLOW_DOWN * dt) if t < v else min(t, v + FOLLOW_UP * dt)
        out[k] = 3.0 * v
    return out


def _events(t, crowd, kills):
    """Game changes the music must answer: crowd clears (>= 2.5 -> <= 1), crowd surges (<= 1 -> >= 2.5 within 4 s),
    8+ kills at once. One event per 4 s."""
    ev, last = [], -1e9
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.1
    w = int(4.0 / dt)
    for k in range(w, len(t)):
        kind = None
        if crowd[k] >= 2.5 and crowd[k - w:k].min() <= 1.0 and crowd[k - 1] < 2.5:
            kind = "surge"
        elif crowd[k] <= 1.0 and crowd[k - w:k].max() >= 2.5 and crowd[k - 1] > 1.0:
            kind = "cleared"
        elif kills[k] >= 8 and kills[k - 1] < 8:
            kind = "kill burst"
        if kind and t[k] - last >= 4.0:
            ev.append((float(t[k]), kind))
            last = t[k]
    return ev


def check(path: str | None = None) -> dict:
    path = path or max((p for p in glob.glob(os.path.join(SIM, "*.json")) if not p.endswith("_goals.json")), key=os.path.getmtime)
    r = json.load(open(path, encoding="utf-8"))
    tl = np.array(r["timeline"], float)
    t, foe, kills, top, lay, boss = (tl[:, i] for i in range(6))
    dt = float(np.median(np.diff(t)))
    crowd = _crowd(foe, dt)
    mins = max((t[-1] - t[0]) / 60.0, 1e-3)
    cues = [c for c in r["cues"] if c.get("net") and c.get("action", "play") == "play"]
    switch = [c for c in cues]
    # stem moves: the top or drums+bass target moving by >= 0.2 (debounced 2 s)
    stem_t, ref, last = [], (top[0], lay[0]), -1e9
    for k in range(1, len(t)):
        if max(abs(top[k] - ref[0]), abs(lay[k] - ref[1])) >= 0.2 and t[k] - last >= 2.0:
            stem_t.append(float(t[k]))
            ref, last = (top[k], lay[k]), t[k]
    move_t = sorted([c["t"] for c in switch] + stem_t)
    ev = _events(t, crowd, kills)
    # 2026-12-11: a surge / clear is timed where the crowd crosses the line, but it starts where the crowd left its
    # old level - stems that follow the crowd move from there (they were counted as "too early"). Kill bursts: at once.
    def onset(e):
        k = int(np.searchsorted(t, e[0]))
        if e[1] == "kill burst":
            return e[0]
        j = k - 1
        if e[1] == "surge":
            while j > 0 and crowd[j] > 1.0 and t[k] - t[j] < 4.0:
                j -= 1
        else:
            while j > 0 and crowd[j] < 2.5 and t[k] - t[j] < 4.0:
                j -= 1
        return float(t[j])
    answered = [e for e in ev if any(onset(e) <= m <= e[0] + ANSWER_S for m in move_t)]

    g = {}
    def tick(k, ok, measured, note=""):
        g[k] = {"ok": None if ok is None else bool(ok), "measured": measured} | ({"note": note} if note else {})

    c_top = float(np.corrcoef(top, crowd)[0, 1]) if np.std(top) > 1e-6 and np.std(crowd) > 1e-6 else 0.0
    low = float(np.mean(top < 0.6))
    rides = len(stem_t) / mins
    # 2026-12-11 user: gentle, with momentum - not someone turning the volume up and down (docs/goals.md G1)
    tick("G1 stems follow the crowd, musically", c_top >= 0.3 and low <= 0.15 and rides <= 6.0,
         f"top vs crowd corr {c_top:.2f} (need 0.3), top < 0.6 for {low:.0%} of the time (max 15%), "
         f"{rides:.1f} stem changes/min (max 6)")
    tick("G2 reacts to every change within 2 s", bool(ev) and len(answered) / len(ev) >= 0.7,
         f"{len(answered)}/{len(ev)} game events answered" + (f" ({', '.join(sorted({e[1] for e in ev}))})" if ev else ""),
         "" if ev else "no game events in this clip")
    rate = len(move_t) / mins
    tick("G3 moves a lot", rate >= 1.6, f"{rate:.1f} audible moves/min ({len(switch)} switches, {len(stem_t)} stem moves)")
    plain = [c for c in switch if (c.get("join") in (None, "cut")) and (c.get("fade") or 0) <= 0.5]
    share = len(plain) / max(1, len(switch))
    kinds = {}
    for c in switch:
        k = c.get("join") or f"{c.get('style')} fade {c.get('fade')}s"
        kinds[k] = kinds.get(k, 0) + 1
    tick("G4 DJ mixing / AI blends everywhere", bool(switch) and share <= 0.2,
         f"{len(plain)}/{len(switch)} switches are plain quick fades/cuts; joins used: {kinds}")
    ph = [c["beat_phase_ms"] for c in switch if c.get("beat_phase_ms") is not None]
    on = float(np.mean(np.array(ph) <= 30)) if ph else 0.0
    tick("G5 beat-matched", bool(ph) and on >= 0.9,
         f"{on:.0%} of {len(ph)} switches within 30 ms of phase" + (f", median {np.median(ph):.0f} ms" if ph else ""))
    sc = [c for c in switch if not c.get("same_song")]
    early = [c for c in sc if c.get("song_len") and c["song_s"] < 0.8 * c["song_len"]
             and not any(abs(c["t"] - e[0]) <= ANSWER_S for e in ev)]
    over = [c for c in sc if c.get("song_len") and c["song_s"] > c["song_len"] + 30]
    end_over = None
    if r["cues"]:
        lc = [c for c in r["cues"] if c.get("song_len")]
        if lc:
            c = lc[-1]
            left = c["song_s"] + (t[-1] - c["t"]) if c.get("same_song") else (t[-1] - c["t"])
            end_over = round(left - c["song_len"], 1) if c.get("same_song") else None
    tick("G6 song changes when due", not early and not over and (end_over is None or end_over <= 30),
         f"{len(sc)} song changes, {len(early)} cut a song short, {len(over)} overstayed"
         + (f"; song still playing {end_over:+.0f} s vs its length at the end" if end_over is not None else ""))
    busy = foe >= 15
    calm = float(np.mean(top[busy] < 0.5)) if busy.any() else 0.0
    tick("G7 never calm in a crowd", calm <= 0.05, f"top < 0.5 for {calm:.0%} of the time with 15+ near",
         "" if busy.any() else "never 15+ near in this clip")
    if boss.any():
        b = float(np.mean(np.minimum(top[boss > 0], lay[boss > 0]) >= 0.9))
        tick("G8 boss = most intense", b >= 0.9, f"stems full {b:.0%} of boss time")
    else:
        tick("G8 boss = most intense", None, "no boss in this clip")
    tick("G9 seamless (no missed joins)", r.get("missed joins", 0) == 0, f"{r.get('missed joins', 0)} joins missed",
         "offline builds are instant: live misses only show in game logs; vocals by code review")
    tick("G10 the user's ear", None, "not asked yet", "ask the user to listen; never assume")
    n_ok = sum(1 for v in g.values() if v["ok"] is True)
    n_m = sum(1 for v in g.values() if v["ok"] is not None)
    out = {"render": os.path.basename(r.get("mp3", path)), "minutes": round(mins, 1), "score": f"{n_ok}/{n_m}",
           "goals": g}
    json.dump(out, open(path[:-5] + "_goals.json", "w", encoding="utf-8"), indent=1)
    return out


def show(out: dict) -> str:
    lines = [f"{out['render']}  ({out['minutes']} min)  ticks {out['score']}"]
    for k, v in out["goals"].items():
        mark = "✓" if v["ok"] is True else "✗" if v["ok"] is False else "?"
        lines.append(f"  {mark} {k}: {v['measured']}" + (f"  [{v['note']}]" if v.get("note") else ""))
    return "\n".join(lines)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(show(check(sys.argv[1] if len(sys.argv) > 1 else None)))
