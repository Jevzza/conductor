"""Does the music's drop land on the clash? A report beside the scoreboard, on the same finished renders (docs/goals.md, listening
round 1: "so that we can time the drop for that"). It promotes nothing and changes none of the scoreboard's own numbers.

  a clash     as the lessons have it (nn/clash.clashes): the player and a group meet after 8 s without. Not counted: at a boss or after
              the mission end. The same list for every net (5th review: leaving out the ones with intense music already on hid a net
              that comes in too early). Each is one of: landed, too early, kept on, missed.
  landed      a horde / peak part begins to be heard from clash.worth() 0.5 on (half a bar around it, about a second and a half late
              or half a second early at most). A hit laid on top counts only within half a bar.
  too early   intense music is on at the clash and began after the last time they were together: before anybody was there.
  kept on     intense music is on since the fight before: neither right nor wrong here.
  by chance   the same count with every clash moved 15 s and 25 s, both ways: what a net that knows nothing of clashes gets.
  needless    the scoreboard's needless moves, and the same without those that led to a landed drop.

  python -m conductor.nn.clash_score <net or tag> [more ...] [--seed N]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

SHIFTS = (-25.0, -15.0, 15.0, 25.0)
LEAD_S = 14.0                                                # a move this long before a landed drop may be its build


def one(rep: dict, stem: str, start: float, moments, tracks) -> dict:
    from . import clash as CL, goal_check as GC, scoreboard as SB
    c = GC.columns(rep)
    t, part = c["t"], c["part"]
    if part is None:
        raise ValueError("this render has no part column")
    _, info = SB._measure(rep, moments, None, tracks)
    end, hot, boss = info["judged until"], part >= 4, c["boss"] > 0
    ons = t[1:][hot[1:] & ~hot[:-1]]                         # an intense part begins to play
    lay = np.array([float(L["t"]) + float(L.get("in") or 0.0) for L in rep.get("layers") or []], np.float64)
    met = CL.met(stem + ".jsonl")
    if met is None:
        raise ValueError(f"{stem}: no enemy numbers")
    at = CL.clashes(met) - start + float(rep.get("t0") or 0.0)
    together = met - start + float(rep.get("t0") or 0.0)
    bars = GC.Bars(rep.get("cues") or [], tracks)
    idx = lambda x: int(np.clip(np.searchsorted(t, x), 0, len(t) - 1))

    def count(times, real=True):
        k, used = {"clashes": 0, "landed": 0, "too early": 0, "kept on": 0, "missed": 0}, []
        for x in times:
            if not (t[0] + 5 <= x <= end - 5) or boss[idx(x)]:
                continue
            k["clashes"] += 1
            half = bars.bar(x) / 2.0
            w = CL.worth(ons - x, half, True) if len(ons) else np.zeros(1)
            h = 0.6 * CL.worth(lay - x, half, True) if len(lay) else np.zeros(1)
            on = hot[idx(x - half - 0.6)]                    # intense already, before a drop could land
            if w.max() >= 0.5 and not on:
                k["landed"] += 1
                used.append(float(ons[int(w.argmax())]))
            elif on:
                o = ons[ons <= x]
                was = together[together < x - 1.0]           # (the clash itself is the first of a new meeting)
                k["too early" if real and len(o) and (not len(was) or o[-1] > was[-1]) else "kept on"] += 1
            elif h.max() >= 0.5:
                k["landed"] += 1
            else:
                k["missed"] += 1
        return k, used
    got, used = count(at)
    ch = [count(at + s, False)[0] for s in SHIFTS]
    idle = info["needless at"]
    lead = [a for a in idle if any(o - LEAD_S <= a <= o + 0.5 for o in used)]
    return {**got, "chance n": sum(x["clashes"] for x in ch), "chance landed": sum(x["landed"] for x in ch),
            "needless": len(idle), "needless, not for a clash": len(idle) - len(lead), "minutes": info["minutes"]}


def of(tag: str, seed: int = 0) -> dict:
    from . import goal_check as GC, scoreboard as SB
    code = next((c for c in SB.homes(tag) if all((*m, seed) in SB._render_files(tag, code=c) for m in SB.HELD12)), "none")
    if code == "none":
        raise RuntimeError(f"{tag}: no full set of renders with seed {seed}")
    files, tracks, tot, per = SB._render_files(tag, code=code), GC._tracks(), {}, {}
    for (stem, k), sd in [(m, seed) for m in SB.HELD12]:
        p = files.get((stem, k, sd))
        if p is None:
            raise RuntimeError(f"no render of {stem} m{k} seed {sd} for {tag}")
        r = one(json.load(open(p, encoding="utf-8")), stem, float(SB._info(stem + ".jsonl")["spans"][k][0]), SB.canon_moments(stem + ".jsonl", k), tracks)
        per[f"{stem}_m{k}"] = r
        for a, b in r.items():
            tot[a] = tot.get(a, 0) + b
    return {"net": tag, "seed": seed, "code": code, "all": tot, "missions": per}


def line(r: dict) -> str:
    a = r["all"]
    sh = lambda k: f"{a[k] / max(1, a['clashes']):.0%}"
    return (f"{r['net']} seed {r['seed']} code {r['code']}: {a['clashes']} clashes in {a['minutes']:.0f} minutes: drop on it {sh('landed')} (by chance "
            f"{a['chance landed'] / max(1, a['chance n']):.0%}), too early {sh('too early')}, intense since the fight before {sh('kept on')}, missed "
            f"{sh('missed')}; needless moves {a['needless'] / a['minutes']:.2f} a minute, {a['needless, not for a clash'] / a['minutes']:.2f} without those before a landed drop")


def main(a=None) -> int:
    from . import clash as CL, scoreboard as SB
    a = list(sys.argv[1:] if a is None else a)
    seed = int(a.pop(a.index("--seed") + 1)) if "--seed" in a else 0
    if not CL.ON:
        print("clash_score: set CONDUCTOR_REAL_FIGHT=1 and CONDUCTOR_CLASH=1 (the clash's own definition)")
        return 2
    for x in [x for x in a if not x.startswith("--")]:
        r = of(SB._tag(x), seed)
        print(line(r), flush=True)
        out = os.path.join(SB.home(r["net"], r["code"]), f"clash_score_s{seed}.json")
        with open(out + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(r, fh, indent=1)
        os.replace(out + ".tmp", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
